#include "strata_tts/audio_tower.hpp"

#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace strata_tts {
namespace {

namespace K = strata::kernels;

#define CK(call)                                                                                     \
    do {                                                                                             \
        cudaError_t _e = (call);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::abort();                                                                            \
        }                                                                                            \
    } while (0)

__device__ __forceinline__ float d_silu(float v) { return v / (1.0f + __expf(-v)); }
__device__ __forceinline__ float d_sigm(float v) { return 1.0f / (1.0f + __expf(-v)); }

__device__ float blk_sum(float v, float* sh) {
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float a = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
        if (threadIdx.x == 0) sh[0] = a;
    }
    __syncthreads();
    return sh[0];
}

// Gather 1 embedding row (F16 or Q8_0) for `codes[t]`, multiply by `masks[t]`, and optionally add `extra[t]`.
// Grid: T, Block: 256.
__global__ void k_tower_gather_emb(const uint8_t* table, bool is_q8, const int32_t* codes, const float* masks,
                                   const float* extra, float* out, int H) {
    const int t = blockIdx.x;
    const int code = codes[t];
    const float mask = masks[t];
    float* dst = out + (size_t)t * H;
    const float* ex = extra ? (extra + (size_t)t * H) : nullptr;

    if (!is_q8) {
        const __half* row = reinterpret_cast<const __half*>(table) + (size_t)code * H;
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            float v = __half2float(row[i]) * mask;
            if (ex) v += ex[i];
            dst[i] = v;
        }
    } else {
        const size_t rb = (size_t)(H / 32) * 34;
        const uint8_t* row = table + (size_t)code * rb;
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            const int b = i >> 5;
            const int j = i & 31;
            const uint8_t* blk = row + (size_t)b * 34;
            const __half dh = *reinterpret_cast<const __half*>(blk);
            const float d = __half2float(dh);
            const int8_t q = static_cast<int8_t>(blk[2 + j]);
            float v = d * (float)q * mask;
            if (ex) v += ex[i];
            dst[i] = v;
        }
    }
}

// Fused RMSNorm(emb, enorm) | RMSNorm(hidden, hnorm) -> eh_cat [T, 2*H]
// Grid: T, Block: 256.
__global__ void k_tower_eh_norm_cat(const float* emb, const float* enorm,
                                    const float* hid, const float* hnorm,
                                    float* cat, int H, float eps) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const float* er = emb + (size_t)t * H;
    const float* hr = hid + (size_t)t * H;
    float* dst = cat + (size_t)t * (2 * H);

    float se = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) se = fmaf(er[i], er[i], se);
    const float re = rsqrtf(blk_sum(se, sh) / (float)H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = er[i] * re * enorm[i];

    float shs = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) shs = fmaf(hr[i], hr[i], shs);
    const float rh = rsqrtf(blk_sum(shs, sh) / (float)H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) dst[H + i] = hr[i] * rh * hnorm[i];
}

__global__ void k_tower_rmsnorm(const float* x, const float* w, float* y, int H, float eps) {
    __shared__ float sh[32];
    const float* xr = x + (size_t)blockIdx.x * H;
    float* yr = y + (size_t)blockIdx.x * H;
    float s = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) s = fmaf(xr[i], xr[i], s);
    const float r = rsqrtf(blk_sum(s, sh) / (float)H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}

__global__ void k_tower_add_rmsnorm(float* x, const float* y, const float* w, float* out, int H, float eps) {
    __shared__ float sh[32];
    float* xr = x + (size_t)blockIdx.x * H;
    const float* yr = y + (size_t)blockIdx.x * H;
    float* orow = out + (size_t)blockIdx.x * H;
    float s = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = xr[i] + yr[i];
        xr[i] = v;
        s = fmaf(v, v, s);
    }
    const float r = rsqrtf(blk_sum(s, sh) / (float)H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) orow[i] = xr[i] * r * w[i];
}

// Tower wqkv layout is CONTIGUOUS blocks: [Q (H*D) | gate (H*D) | K (HKV*D) | V (HKV*D)].
// Applies Q/K RMSNorm (+1 folded) + INTERLEAVED partial RoPE (first n_rot=64 dims in pairs [2i, 2i+1]) + KV cache write.
// Reads `pos0 = *d_pos` (supports CUDA Graph reuse across decoding positions!).
// Grid: (NH + NKV, T), Block: 256 (D=256).
__global__ void __launch_bounds__(256)
k_tower_qkv_rope_kv_write(const float* qkv, const float* q_norm, const float* k_norm,
                          float* q_out, float* gate_out, __half* k_cache, __half* v_cache,
                          int NH, int NKV, int D, int n_rot, float rope_theta, float eps,
                          const int32_t* d_pos0, int max_ctx) {
    __shared__ float sh[32];
    __shared__ float vec[256];
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const int pos = (*d_pos0) + t;
    const int QD = NH * D;
    const int KVD = NKV * D;
    const int total_w = 2 * QD + 2 * KVD;
    const float* row = qkv + (size_t)t * total_w;

    if (head < NH) {
        const float qv = row[head * D + d];
        gate_out[((size_t)t * NH + head) * D + d] = row[QD + head * D + d];
        const float s = blk_sum(qv * qv, sh);
        const float r = rsqrtf(s / (float)D + eps);
        vec[d] = qv * r * q_norm[d];
        __syncthreads();
        float outv = vec[d];
        if (d < n_rot) {
            // INTERLEAVED RoPE (rotary_interleaved=true, GGML_ROPE_TYPE_NORMAL): pairs (2*pair, 2*pair+1)
            const int pair = d >> 1;
            const float freq = powf(rope_theta, -2.0f * (float)pair / (float)n_rot);
            const float ang = (float)pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            const float x0 = vec[2 * pair];
            const float x1 = vec[2 * pair + 1];
            outv = ((d & 1) == 0) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        }
        q_out[((size_t)t * NH + head) * D + d] = outv;
    } else {
        const int kvh = head - NH;
        const float kv = row[2 * QD + kvh * D + d];
        const float vv = row[2 * QD + KVD + kvh * D + d];
        const float s = blk_sum(kv * kv, sh);
        const float r = rsqrtf(s / (float)D + eps);
        vec[d] = kv * r * k_norm[d];
        __syncthreads();
        float outk = vec[d];
        if (d < n_rot) {
            const int pair = d >> 1;
            const float freq = powf(rope_theta, -2.0f * (float)pair / (float)n_rot);
            const float ang = (float)pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            const float x0 = vec[2 * pair];
            const float x1 = vec[2 * pair + 1];
            outk = ((d & 1) == 0) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        }
        const size_t cidx = ((size_t)kvh * max_ctx + pos) * D + d;
        k_cache[cidx] = __float2half(outk);
        v_cache[cidx] = __float2half(vv);
    }
}

// Causal GQA Attention reading `pos0 = *d_pos0` (CUDA Graph friendly) + output gate sigmoid.
// Grid: (NH, T), Block: 256.
__global__ void __launch_bounds__(256)
k_tower_gqa_gated(const float* q, const float* gate, const __half* k_cache, const __half* v_cache,
                  float* out, int NH, int NKV, int D, const int32_t* d_pos0, int max_ctx) {
    __shared__ float sh[32];
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const int kvh = head / (NH / NKV);
    const int seq_len = (*d_pos0) + t + 1;
    const float scale = rsqrtf((float)D);
    const float qv = q[((size_t)t * NH + head) * D + d];
    const __half* kc = k_cache + (size_t)kvh * max_ctx * D;
    const __half* vc = v_cache + (size_t)kvh * max_ctx * D;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int p = 0; p < seq_len; ++p) {
        const float kv = __half2float(kc[(size_t)p * D + d]);
        const float dot = blk_sum(qv * kv, sh) * scale;
        const float m_new = fmaxf(m_max, dot);
        const float exp_old = __expf(m_max - m_new);
        const float exp_cur = __expf(dot - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        acc = acc * exp_old + exp_cur * __half2float(vc[(size_t)p * D + d]);
        m_max = m_new;
    }

    const float g = d_sigm(gate[((size_t)t * NH + head) * D + d]);
    out[((size_t)t * NH + head) * D + d] = (acc / l_sum) * g;
}

__global__ void k_tower_swiglu(const float* g, const float* u, float* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_silu(g[i]) * u[i];
}

__global__ void k_f32_to_f16(const float* src, __half* dst, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

} // namespace

int32_t sample_logits_host(const float* logits, int n, float temperature, int top_k, float top_p,
                           bool greedy, std::mt19937& rng) {
    if (greedy || temperature <= 0.0f || top_k == 1) {
        int32_t best = 0;
        float bv = logits[0];
        for (int i = 1; i < n; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        return best;
    }
    const float inv_t = 1.0f / temperature;
    float max_l = logits[0];
    for (int i = 1; i < n; ++i) if (logits[i] > max_l) max_l = logits[i];

    // Fast path: compute softmax probs once and filter negligible tail (< 1e-6 of peak) before sorting!
    thread_local std::vector<std::pair<float, int32_t>> cands;
    cands.clear();
    double full_sum = 0.0;
    const float cutoff = max_l - 14.0f * temperature;
    for (int i = 0; i < n; ++i) {
        const float lv = logits[i];
        if (lv >= cutoff) {
            const float p = std::exp((lv - max_l) * inv_t);
            full_sum += p;
            cands.emplace_back(p, i);
        }
    }
    if (cands.empty()) return 0;
    const int k = std::max(1, std::min((int)cands.size(), top_k));
    if (k < (int)cands.size()) {
        std::nth_element(cands.begin(), cands.begin() + k, cands.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        cands.resize((size_t)k);
    }
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    const double thresh_sum = (double)top_p * full_sum;
    double cum = 0.0;
    size_t keep = 1;
    for (size_t i = 0; i < cands.size(); ++i) {
        cum += cands[i].first;
        keep = i + 1;
        if (cum >= thresh_sum) break;
    }
    const double r = std::generate_canonical<double, 53>(rng) * cum;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += cands[i].first;
        if (r <= acc) return cands[i].second;
    }
    return cands[keep - 1].second;
}

Drama3AudioTower::~Drama3AudioTower() {
    if (shared_graph_) cudaGraphExecDestroy(shared_graph_);
    for (auto g : res_graphs_) if (g) cudaGraphExecDestroy(g);
    for (void* p : gpu_allocs_) cudaFree(p);
    if (h_logits_pin_) cudaFreeHost(h_logits_pin_);
    if (h_extra_pin_) cudaFreeHost(h_extra_pin_);
    if (h_hidden_pin_) cudaFreeHost(h_hidden_pin_);
    if (h_scalar_pin_) cudaFreeHost(h_scalar_pin_);
    if (cublas_) cublasDestroy(cublas_);
}

bool Drama3AudioTower::init(const Drama3Gguf& gguf, const Drama3Config& cfg, const EngineOptions& opt,
                            const std::vector<float>& code_emb_host, cudaStream_t stream, std::string& err) {
    cfg_ = cfg;
    opt_ = opt;
    max_ctx_ = opt.max_context;
    use_q8_ = opt.tower_q8;
    use_graph_ = opt.tower_graph;
    stream_ = stream;
    code_emb_host_ = &code_emb_host;

    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS || cublasSetStream(cublas_, stream_) != CUBLAS_STATUS_SUCCESS) {
        err = "AudioTower cublasCreate failed";
        return false;
    }

    auto gmalloc = [&](size_t bytes, bool zero = false) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("AudioTower cudaMalloc OOM");
        if (zero) CK(cudaMemset(p, 0, bytes));
        gpu_allocs_.push_back(p);
        return p;
    };

    auto upload_f32_plus1 = [&](const std::string& name) -> const float* {
        const GgufTensor& t = gguf.require(name);
        std::vector<float> v = gguf.read_all_f32(t, 1.0f, false);
        size_t nb = v.size() * sizeof(float);
        float* d = static_cast<float*>(gmalloc(nb));
        CK(cudaMemcpy(d, v.data(), nb, cudaMemcpyHostToDevice));
        vram_bytes_ += nb;
        return d;
    };

    auto upload_tmat = [&](const std::string& name) -> TowerMat {
        const GgufTensor& t = gguf.require(name);
        TowerMat m;
        m.n_in = (int)t.dims[0];
        m.n_out = (int)t.dims[1];
        if (use_q8_) {
            std::vector<uint8_t> q8 = gguf.convert_to_q8_0(t);
            m.d = static_cast<uint8_t*>(gmalloc(q8.size()));
            CK(cudaMemcpy(m.d, q8.data(), q8.size(), cudaMemcpyHostToDevice));
            m.is_q8 = true;
            vram_bytes_ += q8.size();
        } else {
            // Keep native FP16
            if (t.type != 1) throw std::runtime_error("AudioTower FP16 mode expects F16 weight: " + name);
            m.d = static_cast<uint8_t*>(gmalloc(t.n_bytes));
            CK(cudaMemcpy(m.d, gguf.data(t), t.n_bytes, cudaMemcpyHostToDevice));
            m.is_q8 = false;
            vram_bytes_ += t.n_bytes;
        }
        return m;
    };

    try {
        const int64_t n_total = cfg.tower_shared_layers + cfg.tower_residual_layers;
        layers_.resize((size_t)n_total);
        res_graphs_.assign((size_t)cfg.tower_residual_layers, nullptr);

        for (int64_t idx = 0; idx < n_total; ++idx) {
            const bool shared = idx < cfg.tower_shared_layers;
            const int64_t local = shared ? idx : (idx - cfg.tower_shared_layers);
            const std::string p = std::string("model_weights/") +
                (shared ? "audio_decoder_mtp_shared.layers." : "audio_decoder_mtp.layers.") + std::to_string(local);
            Layer& L = layers_[(size_t)idx];

            // Embedding table [4096, 2048]
            {
                const GgufTensor& te = gguf.require(p + (shared ? ".semantic_embedding.weight" : ".codebook_embedding.weight"));
                if (use_q8_) {
                    std::vector<uint8_t> q8 = gguf.convert_to_q8_0(te);
                    L.d_emb = static_cast<uint8_t*>(gmalloc(q8.size()));
                    CK(cudaMemcpy(L.d_emb, q8.data(), q8.size(), cudaMemcpyHostToDevice));
                    L.emb_is_q8 = true;
                    vram_bytes_ += q8.size();
                } else {
                    L.d_emb = static_cast<uint8_t*>(gmalloc(te.n_bytes));
                    CK(cudaMemcpy(L.d_emb, gguf.data(te), te.n_bytes, cudaMemcpyHostToDevice));
                    L.emb_is_q8 = false;
                    vram_bytes_ += te.n_bytes;
                }
            }

            L.enorm = upload_f32_plus1(p + ".enorm.weight");
            L.hnorm = upload_f32_plus1(p + ".hnorm.weight");
            L.eh = upload_tmat(p + ".eh_proj.weight");
            L.final_norm = upload_f32_plus1(p + ".final_layernorm.weight");

            const std::string tr = p + ".transformer_layer";
            L.input_norm = upload_f32_plus1(tr + ".attention_norm.weight");
            L.post_norm = upload_f32_plus1(tr + ".ffn_norm.weight");
            L.qkv = upload_tmat(tr + ".attention.wqkv.weight");
            L.q_norm = upload_f32_plus1(tr + ".attention.q_norm.weight");
            L.k_norm = upload_f32_plus1(tr + ".attention.k_norm.weight");
            L.wo = upload_tmat(tr + ".attention.wo.weight");
            L.gate = upload_tmat(tr + ".feed_forward.w1.weight");
            L.up = upload_tmat(tr + ".feed_forward.w3.weight");
            L.down = upload_tmat(tr + ".feed_forward.w2.weight");
            if (!shared) {
                L.head = upload_tmat("model_weights/audio_decoder_mtp.heads." + std::to_string(local) + ".weight");
            }

            const size_t kvb = (size_t)cfg.tower_kv_heads * max_ctx_ * cfg.tower_head_dim * sizeof(__half);
            L.d_k_cache = static_cast<__half*>(gmalloc(kvb, true));
            L.d_v_cache = static_cast<__half*>(gmalloc(kvb, true));
            vram_kv_bytes_ += 2 * kvb;
        }

        // Bound AudioTower scratch to 128-frame prefill chunks (saves ~380 MiB VRAM vs allocating for full max_ctx!)
        constexpr size_t kTowerChunk = 128;
        const size_t T = std::min<size_t>((size_t)max_ctx_, kTowerChunk);
        const size_t H = (size_t)cfg.hidden_size;
        const size_t QD = (size_t)(cfg.tower_heads * cfg.tower_head_dim);
        const size_t KVD = (size_t)(cfg.tower_kv_heads * cfg.tower_head_dim);
        const size_t FF = (size_t)cfg.tower_ff;

        d_hidden_ = static_cast<float*>(gmalloc(T * H * 4));
        d_emb_ = static_cast<float*>(gmalloc(T * H * 4));
        d_extra_ = static_cast<float*>(gmalloc(T * H * 4));
        d_eh_cat_ = static_cast<float*>(gmalloc(T * 2 * H * 4));
        d_mixed_ = static_cast<float*>(gmalloc(T * H * 4));
        d_norm_ = static_cast<float*>(gmalloc(T * H * 4));
        d_qkv_ = static_cast<float*>(gmalloc(T * (2 * QD + 2 * KVD) * 4));
        d_q_ = static_cast<float*>(gmalloc(T * QD * 4));
        d_gate_ = static_cast<float*>(gmalloc(T * QD * 4));
        d_att_ = static_cast<float*>(gmalloc(T * QD * 4));
        d_proj_ = static_cast<float*>(gmalloc(T * H * 4));
        d_ff_g_ = static_cast<float*>(gmalloc(T * FF * 4));
        d_ff_u_ = static_cast<float*>(gmalloc(T * FF * 4));
        d_ff_h_ = static_cast<float*>(gmalloc(T * FF * 4));
        d_logits_ = static_cast<float*>(gmalloc((size_t)cfg.codebook_size * 4));

        const int max_in = (int)std::max<size_t>({2 * H, QD, FF});
        d_q8_ = gmalloc(K::native_q8_1_bytes(max_in, 1) * T);
        if (!use_q8_) {
            d_x16_ = static_cast<__half*>(gmalloc(T * (size_t)max_in * sizeof(__half)));
        }

        d_pos_ = static_cast<int32_t*>(gmalloc(sizeof(int32_t), true));
        d_code_ = static_cast<int32_t*>(gmalloc(sizeof(int32_t), true));
        d_mask_ = static_cast<float*>(gmalloc(sizeof(float), true));
        d_codes_prefill_ = static_cast<int32_t*>(gmalloc(T * sizeof(int32_t)));
        d_masks_prefill_ = static_cast<float*>(gmalloc(T * sizeof(float)));

        CK(cudaHostAlloc(&h_logits_pin_, (size_t)cfg.codebook_size * sizeof(float), cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_extra_pin_, H * sizeof(float), cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_hidden_pin_, H * sizeof(float), cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_scalar_pin_, 4 * sizeof(int32_t), cudaHostAllocDefault));

        std::fprintf(stderr, "[strata-tts] AudioTower ready (13 layers, %s): weights=%.2f GiB, KV=%.2f MiB, graph=%s\n",
                     use_q8_ ? "W8A16 Q8_0 online quantized" : "FP16 exact",
                     (double)vram_bytes_ / (1 << 30), (double)vram_kv_bytes_ / (1 << 20),
                     use_graph_ ? "ON" : "OFF");
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

void Drama3AudioTower::reset() {
    const size_t kvb = (size_t)cfg_.tower_kv_heads * max_ctx_ * cfg_.tower_head_dim * sizeof(__half);
    for (auto& L : layers_) {
        CK(cudaMemsetAsync(L.d_k_cache, 0, kvb, stream_));
        CK(cudaMemsetAsync(L.d_v_cache, 0, kvb, stream_));
    }
    CK(cudaStreamSynchronize(stream_));
}

void Drama3AudioTower::compute_extra_host(const Drama3Frame& frame, float* out_f32) const {
    const size_t H = (size_t)cfg_.hidden_size;
    std::memset(out_f32, 0, H * sizeof(float));
    if (!cfg_.is_semantic(frame[0])) return;
    for (int64_t book = 1 + cfg_.vq_backbone_codebooks; book < 10; ++book) {
        const int32_t code = frame[(size_t)(book + 1)];
        const float* ce = code_emb_host_->data() + ((size_t)book * (size_t)cfg_.codebook_size + (size_t)code) * H;
        for (size_t d = 0; d < H; ++d) out_f32[d] += ce[d];
    }
}

void Drama3AudioTower::mm_tower(const TowerMat& w, const float* x_f32, void* x_q8, float* y_f32, int T, bool reuse_q8) {
    if (w.is_q8) {
        const size_t q8_stride = K::native_q8_1_bytes(w.n_in, 1);
        if (!reuse_q8) {
            for (int off = 0; off < T; off += 8) {
                const int nc = std::min(8, T - off);
                K::native_quantize_q8_1(x_f32 + (size_t)off * w.n_in,
                                        static_cast<uint8_t*>(x_q8) + (size_t)off * q8_stride, w.n_in, nc, stream_);
            }
        }
        for (int off = 0; off < T; off += 8) {
            const int nc = std::min(8, T - off);
            K::native_q8_0_mmvq(w.d, static_cast<const uint8_t*>(x_q8) + (size_t)off * q8_stride,
                                y_f32 + (size_t)off * w.n_out, w.n_in, w.n_out, nc, stream_);
        }
    } else {
        // FP16 weight [n_out, n_in] row-major -> col-major [n_in, n_out], x_f16 [n_in, T], y_f32 [n_out, T]
        if (!reuse_q8) {
            const int64_t n = (int64_t)T * w.n_in;
            k_f32_to_f16<<<(n + 255) / 256, 256, 0, stream_>>>(x_f32, d_x16_, n);
        }
        const float one = 1.0f, zero = 0.0f;
        cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, w.n_out, T, w.n_in,
                     &one, w.d, CUDA_R_16F, w.n_in,
                     d_x16_, CUDA_R_16F, w.n_in,
                     &zero, y_f32, CUDA_R_32F, w.n_out,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
}

void Drama3AudioTower::run_layer_step_device(int li, bool has_extra, bool compute_head) {
    const Layer& L = layers_[(size_t)li];
    const int H = (int)cfg_.hidden_size;
    const int NH = (int)cfg_.tower_heads;
    const int NKV = (int)cfg_.tower_kv_heads;
    const int D = (int)cfg_.tower_head_dim;
    const int FF = (int)cfg_.tower_ff;

    k_tower_gather_emb<<<1, 256, 0, stream_>>>(L.d_emb, L.emb_is_q8, d_code_, d_mask_,
                                               has_extra ? d_extra_ : nullptr, d_emb_, H);
    k_tower_eh_norm_cat<<<1, 256, 0, stream_>>>(d_emb_, L.enorm, d_hidden_, L.hnorm, d_eh_cat_, H, cfg_.tower_rms_eps);
    mm_tower(L.eh, d_eh_cat_, d_q8_, d_mixed_, 1, false);
    k_tower_rmsnorm<<<1, 256, 0, stream_>>>(d_mixed_, L.input_norm, d_norm_, H, cfg_.tower_rms_eps);
    mm_tower(L.qkv, d_norm_, d_q8_, d_qkv_, 1, false);

    k_tower_qkv_rope_kv_write<<<dim3(NH + NKV, 1), 256, 0, stream_>>>(
        d_qkv_, L.q_norm, L.k_norm, d_q_, d_gate_, L.d_k_cache, L.d_v_cache,
        NH, NKV, D, (int)cfg_.tower_n_rot, cfg_.tower_rope_theta, cfg_.tower_rms_eps, d_pos_, max_ctx_);
    k_tower_gqa_gated<<<dim3(NH, 1), 256, 0, stream_>>>(
        d_q_, d_gate_, L.d_k_cache, L.d_v_cache, d_att_, NH, NKV, D, d_pos_, max_ctx_);
    mm_tower(L.wo, d_att_, d_q8_, d_proj_, 1, false);

    k_tower_add_rmsnorm<<<1, 256, 0, stream_>>>(d_mixed_, d_proj_, L.post_norm, d_norm_, H, cfg_.tower_rms_eps);
    mm_tower(L.gate, d_norm_, d_q8_, d_ff_g_, 1, false);
    mm_tower(L.up, d_norm_, d_q8_, d_ff_u_, 1, true);
    k_tower_swiglu<<<(FF + 255) / 256, 256, 0, stream_>>>(d_ff_g_, d_ff_u_, d_ff_h_, FF);
    mm_tower(L.down, d_ff_h_, d_q8_, d_proj_, 1, false);

    // Final residual + final_layernorm -> next d_hidden_
    k_tower_add_rmsnorm<<<1, 256, 0, stream_>>>(d_mixed_, d_proj_, L.final_norm, d_hidden_, H, cfg_.tower_rms_eps);

    if (compute_head && L.head.d) {
        mm_tower(L.head, d_hidden_, d_q8_, d_logits_, 1, false);
    }
}

void Drama3AudioTower::run_layer_prefill(int li, int T, int pos0, bool has_extra) {
    const Layer& L = layers_[(size_t)li];
    const int H = (int)cfg_.hidden_size;
    const int NH = (int)cfg_.tower_heads;
    const int NKV = (int)cfg_.tower_kv_heads;
    const int D = (int)cfg_.tower_head_dim;
    const int FF = (int)cfg_.tower_ff;

    CK(cudaMemcpyAsync(d_pos_, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    k_tower_gather_emb<<<T, 256, 0, stream_>>>(L.d_emb, L.emb_is_q8, d_codes_prefill_, d_masks_prefill_,
                                               has_extra ? d_extra_ : nullptr, d_emb_, H);
    k_tower_eh_norm_cat<<<T, 256, 0, stream_>>>(d_emb_, L.enorm, d_hidden_, L.hnorm, d_eh_cat_, H, cfg_.tower_rms_eps);
    mm_tower(L.eh, d_eh_cat_, d_q8_, d_mixed_, T, false);
    k_tower_rmsnorm<<<T, 256, 0, stream_>>>(d_mixed_, L.input_norm, d_norm_, H, cfg_.tower_rms_eps);
    mm_tower(L.qkv, d_norm_, d_q8_, d_qkv_, T, false);

    k_tower_qkv_rope_kv_write<<<dim3(NH + NKV, T), 256, 0, stream_>>>(
        d_qkv_, L.q_norm, L.k_norm, d_q_, d_gate_, L.d_k_cache, L.d_v_cache,
        NH, NKV, D, (int)cfg_.tower_n_rot, cfg_.tower_rope_theta, cfg_.tower_rms_eps, d_pos_, max_ctx_);
    k_tower_gqa_gated<<<dim3(NH, T), 256, 0, stream_>>>(
        d_q_, d_gate_, L.d_k_cache, L.d_v_cache, d_att_, NH, NKV, D, d_pos_, max_ctx_);
    mm_tower(L.wo, d_att_, d_q8_, d_proj_, T, false);

    k_tower_add_rmsnorm<<<T, 256, 0, stream_>>>(d_mixed_, d_proj_, L.post_norm, d_norm_, H, cfg_.tower_rms_eps);
    mm_tower(L.gate, d_norm_, d_q8_, d_ff_g_, T, false);
    mm_tower(L.up, d_norm_, d_q8_, d_ff_u_, T, true);
    k_tower_swiglu<<<((int64_t)T * FF + 255) / 256, 256, 0, stream_>>>(d_ff_g_, d_ff_u_, d_ff_h_, (int64_t)T * FF);
    mm_tower(L.down, d_ff_h_, d_q8_, d_proj_, T, false);
    k_tower_add_rmsnorm<<<T, 256, 0, stream_>>>(d_mixed_, d_proj_, L.final_norm, d_hidden_, H, cfg_.tower_rms_eps);
}

void Drama3AudioTower::prefill(const std::vector<float>& backbone_hidden_f32, const std::vector<Drama3Frame>& frames, int64_t prefix) {
    if (frames.size() <= 1) return;
    const int total_T = (int)frames.size() - 1;
    const size_t H = (size_t)cfg_.hidden_size;
    constexpr int kTowerChunk = 128;

    for (int done = 0; done < total_T; done += kTowerChunk) {
        const int T = std::min(kTowerChunk, total_T - done);
        CK(cudaMemcpyAsync(d_hidden_, backbone_hidden_f32.data() + (size_t)done * H, (size_t)T * H * sizeof(float),
                           cudaMemcpyHostToDevice, stream_));
        std::vector<float> masks((size_t)T);
        std::vector<float> extra((size_t)T * H);
        for (int r = 0; r < T; ++r) {
            const size_t idx = (size_t)(done + r);
            masks[(size_t)r] = cfg_.is_semantic(frames[idx + 1][0]) ? 1.0f : 0.0f;
            compute_extra_host(frames[idx], extra.data() + (size_t)r * H);
        }
        CK(cudaMemcpyAsync(d_masks_prefill_, masks.data(), (size_t)T * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CK(cudaMemcpyAsync(d_extra_, extra.data(), (size_t)T * H * sizeof(float), cudaMemcpyHostToDevice, stream_));

        std::vector<int32_t> codes((size_t)T);
        const int n_total = (int)(cfg_.tower_shared_layers + cfg_.tower_residual_layers);
        for (int li = 0; li < n_total; ++li) {
            const int book = (li < (int)cfg_.tower_shared_layers) ? 0 : (li - (int)cfg_.tower_shared_layers);
            for (int r = 0; r < T; ++r) codes[(size_t)r] = frames[(size_t)(done + r + 1)][(size_t)(1 + book)];
            CK(cudaMemcpyAsync(d_codes_prefill_, codes.data(), (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            run_layer_prefill(li, T, (int)(prefix + done), li == 0);
        }
    }
    CK(cudaStreamSynchronize(stream_));
}

Drama3Frame Drama3AudioTower::decode_frame(const float* backbone_hidden_f32, const Drama3Frame& current,
                                           int32_t semantic_code, int64_t position,
                                           float temperature, int top_k, float top_p, bool greedy,
                                           std::mt19937& rng, double* sampling_ms_acc) {
    const size_t H = (size_t)cfg_.hidden_size;
    std::memcpy(h_hidden_pin_, backbone_hidden_f32, H * sizeof(float));
    compute_extra_host(current, h_extra_pin_);

    const int32_t pos32 = (int32_t)position;
    const float mask1 = 1.0f;
    h_scalar_pin_[0] = pos32;
    h_scalar_pin_[1] = semantic_code;

    CK(cudaMemcpyAsync(d_hidden_, h_hidden_pin_, H * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(d_extra_, h_extra_pin_, H * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(d_pos_, &h_scalar_pin_[0], sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(d_code_, &h_scalar_pin_[1], sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(d_mask_, &mask1, sizeof(float), cudaMemcpyHostToDevice, stream_));

    // 1. Run 4 shared enrichment layers (captured as a single CUDA Graph!)
    if (use_graph_) {
        if (!shared_graph_) {
            cudaGraph_t g = nullptr;
            CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            for (int li = 0; li < (int)cfg_.tower_shared_layers; ++li) {
                run_layer_step_device(li, li == 0, false);
            }
            CK(cudaStreamEndCapture(stream_, &g));
            CK(cudaGraphInstantiate(&shared_graph_, g, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(g));
        }
        CK(cudaGraphLaunch(shared_graph_, stream_));
    } else {
        for (int li = 0; li < (int)cfg_.tower_shared_layers; ++li) {
            run_layer_step_device(li, li == 0, false);
        }
    }

    Drama3Frame out{};
    out[0] = cfg_.semantic_begin + semantic_code;
    out[1] = semantic_code;

    // 2. Run 9 residual codebook layers (each captured as its own CUDA Graph + tiny 16KB logits sample!)
    int32_t cur_code = semantic_code;
    for (int r = 0; r < (int)cfg_.tower_residual_layers; ++r) {
        const int li = (int)cfg_.tower_shared_layers + r;
        if (r > 0) {
            h_scalar_pin_[1] = cur_code;
            CK(cudaMemcpyAsync(d_code_, &h_scalar_pin_[1], sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        }
        if (use_graph_) {
            if (!res_graphs_[(size_t)r]) {
                cudaGraph_t g = nullptr;
                CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
                run_layer_step_device(li, false, true);
                CK(cudaStreamEndCapture(stream_, &g));
                CK(cudaGraphInstantiate(&res_graphs_[(size_t)r], g, nullptr, nullptr, 0));
                CK(cudaGraphDestroy(g));
            }
            CK(cudaGraphLaunch(res_graphs_[(size_t)r], stream_));
        } else {
            run_layer_step_device(li, false, true);
        }
        CK(cudaMemcpyAsync(h_logits_pin_, d_logits_, (size_t)cfg_.codebook_size * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CK(cudaStreamSynchronize(stream_));

        const auto ts0 = std::chrono::steady_clock::now();
        cur_code = sample_logits_host(h_logits_pin_, cfg_.codebook_size, temperature, top_k, top_p, greedy, rng);
        if (sampling_ms_acc) {
            *sampling_ms_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        }
        out[(size_t)(2 + r)] = cur_code;
    }

    return out;
}

TowerSnapshot Drama3AudioTower::capture_snapshot(int64_t valid_len) const {
    TowerSnapshot snap;
    snap.pos = valid_len;
    const size_t kv_head_b = (size_t)valid_len * cfg_.tower_head_dim * sizeof(__half);
    snap.kv_blob.resize(layers_.size() * 2 * (size_t)cfg_.tower_kv_heads * kv_head_b);
    size_t off = 0;
    for (const auto& L : layers_) {
        for (int h = 0; h < (int)cfg_.tower_kv_heads; ++h) {
            CK(cudaMemcpyAsync(snap.kv_blob.data() + off, L.d_k_cache + (size_t)h * max_ctx_ * cfg_.tower_head_dim,
                               kv_head_b, cudaMemcpyDeviceToHost, stream_));
            off += kv_head_b;
            CK(cudaMemcpyAsync(snap.kv_blob.data() + off, L.d_v_cache + (size_t)h * max_ctx_ * cfg_.tower_head_dim,
                               kv_head_b, cudaMemcpyDeviceToHost, stream_));
            off += kv_head_b;
        }
    }
    CK(cudaStreamSynchronize(stream_));
    return snap;
}

void Drama3AudioTower::restore_snapshot(const TowerSnapshot& snap) {
    const size_t kv_head_b = (size_t)snap.pos * cfg_.tower_head_dim * sizeof(__half);
    size_t off = 0;
    for (auto& L : layers_) {
        for (int h = 0; h < (int)cfg_.tower_kv_heads; ++h) {
            CK(cudaMemcpyAsync(L.d_k_cache + (size_t)h * max_ctx_ * cfg_.tower_head_dim, snap.kv_blob.data() + off,
                               kv_head_b, cudaMemcpyHostToDevice, stream_));
            off += kv_head_b;
            CK(cudaMemcpyAsync(L.d_v_cache + (size_t)h * max_ctx_ * cfg_.tower_head_dim, snap.kv_blob.data() + off,
                               kv_head_b, cudaMemcpyHostToDevice, stream_));
            off += kv_head_b;
        }
    }
    CK(cudaStreamSynchronize(stream_));
}

} // namespace strata_tts
