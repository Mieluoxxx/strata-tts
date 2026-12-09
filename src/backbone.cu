#include "strata_tts/backbone.hpp"

#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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

constexpr int kThreads = 256;

__device__ __forceinline__ float d_silu(float v) { return v / (1.0f + __expf(-v)); }
__device__ __forceinline__ float d_sigm(float v) { return 1.0f / (1.0f + __expf(-v)); }
__device__ __forceinline__ float d_softplus(float v) { return v > 20.0f ? v : log1pf(__expf(v)); }

__device__ float block_reduce_sum(float v, float* sh) {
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

__global__ void k_rmsnorm(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[32];
    const float* xr = x + (size_t)blockIdx.x * n;
    float* yr = y + (size_t)blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        s = fmaf(v, v, s);
    }
    const float r = rsqrtf(block_reduce_sum(s, sh) / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}

__global__ void k_add_inplace(float* x, const float* y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

// GDN alpha/beta epilogue after cuBLAS/GEMV:
// alpha[t, hv] = softplus(alpha[t, hv] + dt[hv]) * ssm_a[hv]
// beta[t, hv]  = sigmoid(beta[t, hv])
__global__ void k_gdn_ab_epilogue(float* alpha, float* beta, const float* dt, const float* ssm_a, int HV, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= HV * T) return;
    const int r = idx % HV;
    alpha[idx] = d_softplus(alpha[idx] + dt[r]) * ssm_a[r];
    beta[idx] = d_sigm(beta[idx]);
}

// GDN causal conv1d (kernel=4) + SiLU + per-head L2 norm on Q and K (first 2*HK heads of 128).
// History layout: [C][3]. Weight layout: [C][4].
__global__ void __launch_bounds__(128)
k_gdn_conv_l2(float* hist, const float* qkv, const float* w, float* out, int C, int qk_heads, float eps, int T) {
    __shared__ float part[4];
    const int c = blockIdx.x * 128 + threadIdx.x;
    const bool is_qk = (int)blockIdx.x < qk_heads;
    float v0 = hist[c * 3 + 0];
    float v1 = hist[c * 3 + 1];
    float v2 = hist[c * 3 + 2];
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int t = 0; t < T; ++t) {
        const float x = qkv[(size_t)t * C + c];
        const float sum = fmaf(v0, w0, fmaf(v1, w1, fmaf(v2, w2, x * w3)));
        v0 = v1; v1 = v2; v2 = x;
        float y = d_silu(sum);
        if (is_qk) {
            float ss = y * y;
            for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
            if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
            __syncthreads();
            const float norm2 = part[0] + part[1] + part[2] + part[3];
            y *= rsqrtf(norm2 + eps);
            __syncthreads();
        }
        out[(size_t)t * C + c] = y;
    }
    hist[c * 3 + 0] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

// GDN recurrence + SiLU-gated RMSNorm (Drama-3 / HF native head mapping: repeat_interleave qh = head / (HV / HK) = head / 2).
// Block = (128, 4), Grid = HV (32). State layout: [row][head][col] = [128][32][128].
__global__ void __launch_bounds__(512)
k_gdn_recurrence(float* state, const float* h, int C, const float* gate, const float* beta,
                 const float* z, const float* gamma, float eps, float* y, int HK, int HV, int T) {
    constexpr int S = 128, RG = 4, RPG = 32;
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[16];
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int tid = rg * S + col;
    const int qh = head / (HV / HK); // CRITICAL: HF/Drama-3 repeat_interleave mapping!
    const int ZV = HV * S;
    float s[RPG];
    float* base = state + ((size_t)(rg * RPG) * HV + head) * S + col;
    const size_t row_stride = (size_t)HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < T; ++t) {
        const float* ht = h + (size_t)t * C;
        if (tid < S) {
            sk[tid] = ht[HK * S + qh * S + tid];
            sq[tid] = ht[qh * S + tid];
        }
        __syncthreads();
        const float g = __expf(gate[(size_t)t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[(size_t)t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float)S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float)S + eps);
            const float zz = z[(size_t)t * ZV + head * S + col];
            y[(size_t)t * ZV + head * S + col] = oc * scale * gamma[col] * d_silu(zz);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

// Split q_proj [T, H, 2*D] into Q [T, H, D] (with RMSNorm + NeoX partial RoPE) and gate [T, H, D].
// Also handles K [T, HKV, D] (RMSNorm + NeoX partial RoPE) + write K/V into FP16 KV cache.
// Grid: (H + HKV, T), Block: 256 (D = 256).
__global__ void __launch_bounds__(256)
k_qk_norm_rope_kv_write(const float* qg, const float* k_in, const float* v_in,
                        const float* q_norm, const float* k_norm,
                        float* q_out, float* gate_out, __half* k_cache, __half* v_cache,
                        int H, int HKV, int D, int n_rot, float rope_theta, float eps,
                        int pos0, int max_ctx) {
    __shared__ float sh[32];
    __shared__ float vec[256];
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    const int pos = pos0 + t;

    if (head < H) {
        const float* src = qg + ((size_t)t * H + head) * (2 * D);
        const float qv = src[d];
        gate_out[((size_t)t * H + head) * D + d] = src[D + d];
        const float s = block_reduce_sum(qv * qv, sh);
        const float r = rsqrtf(s / (float)D + eps);
        vec[d] = qv * r * q_norm[d];
        __syncthreads();
        float outv = vec[d];
        const int half_rot = n_rot / 2;
        if (d < n_rot) {
            const int pair = d < half_rot ? d : (d - half_rot);
            const float freq = powf(rope_theta, -2.0f * (float)pair / (float)n_rot);
            const float ang = (float)pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            const float x0 = vec[pair];
            const float x1 = vec[pair + half_rot];
            outv = (d < half_rot) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        }
        q_out[((size_t)t * H + head) * D + d] = outv;
    } else {
        const int kvh = head - H;
        const float* ksrc = k_in + ((size_t)t * HKV + kvh) * D;
        const float* vsrc = v_in + ((size_t)t * HKV + kvh) * D;
        const float kv = ksrc[d];
        const float s = block_reduce_sum(kv * kv, sh);
        const float r = rsqrtf(s / (float)D + eps);
        vec[d] = kv * r * k_norm[d];
        __syncthreads();
        float outk = vec[d];
        const int half_rot = n_rot / 2;
        if (d < n_rot) {
            const int pair = d < half_rot ? d : (d - half_rot);
            const float freq = powf(rope_theta, -2.0f * (float)pair / (float)n_rot);
            const float ang = (float)pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            const float x0 = vec[pair];
            const float x1 = vec[pair + half_rot];
            outk = (d < half_rot) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        }
        const size_t cache_idx = ((size_t)kvh * max_ctx + pos) * D + d;
        k_cache[cache_idx] = __float2half(outk);
        v_cache[cache_idx] = __float2half(vsrc[d]);
    }
}

// Causal GQA Attention (online softmax, FP16 KV cache, F32 accumulation) + output gate sigmoid multiply.
// Grid: (H, T), Block: 256 (D = 256).
__global__ void __launch_bounds__(256)
k_gqa_attn_gated(const float* q, const float* gate, const __half* k_cache, const __half* v_cache,
                 float* out, int H, int HKV, int D, int pos0, int max_ctx) {
    __shared__ float sh[32];
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const int kvh = head / (H / HKV);
    const int seq_len = pos0 + t + 1;
    const float scale = rsqrtf((float)D);
    const float qv = q[((size_t)t * H + head) * D + d];
    const __half* kc = k_cache + (size_t)kvh * max_ctx * D;
    const __half* vc = v_cache + (size_t)kvh * max_ctx * D;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int p = 0; p < seq_len; ++p) {
        const float kv = __half2float(kc[(size_t)p * D + d]);
        const float dot = block_reduce_sum(qv * kv, sh) * scale;
        const float m_new = fmaxf(m_max, dot);
        const float exp_old = __expf(m_max - m_new);
        const float exp_cur = __expf(dot - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        acc = acc * exp_old + exp_cur * __half2float(vc[(size_t)p * D + d]);
        m_max = m_new;
    }

    const float g = d_sigm(gate[((size_t)t * H + head) * D + d]);
    out[((size_t)t * H + head) * D + d] = (acc / l_sum) * g;
}

// Router softmax + top-K selection + normalized top-K weights (norm_topk_prob=true).
// Grid: T, Block: 256 (NE = 256).
__global__ void __launch_bounds__(256)
k_router_topk(const float* logits, int32_t* ids, float* wts, int NE, int K_top) {
    __shared__ float sh_val[256];
    __shared__ int32_t sh_idx[256];
    const int t = blockIdx.x;
    const int i = threadIdx.x;
    const float v = (i < NE) ? logits[(size_t)t * NE + i] : -1e30f;
    sh_val[i] = v;
    __syncthreads();

    // Softmax over 256 experts
    float mx = sh_val[0];
    for (int k = 1; k < NE; ++k) mx = fmaxf(mx, sh_val[k]);
    float ex = (i < NE) ? __expf(v - mx) : 0.0f;
    sh_val[i] = ex;
    __syncthreads();
    if (i == 0) {
        float sum = 0.0f;
        for (int k = 0; k < NE; ++k) sum += sh_val[k];
        const float inv = 1.0f / sum;
        for (int k = 0; k < NE; ++k) {
            sh_val[k] *= inv;
            sh_idx[k] = k;
        }
        // Selection of top K_top (K_top = 8)
        float top_sum = 0.0f;
        for (int k = 0; k < K_top; ++k) {
            int best = k;
            float bv = sh_val[k];
            for (int j = k + 1; j < NE; ++j) {
                if (sh_val[j] > bv) { bv = sh_val[j]; best = j; }
            }
            if (best != k) {
                float tv = sh_val[k]; sh_val[k] = sh_val[best]; sh_val[best] = tv;
                int ti = sh_idx[k]; sh_idx[k] = sh_idx[best]; sh_idx[best] = ti;
            }
            ids[(size_t)t * K_top + k] = sh_idx[k];
            wts[(size_t)t * K_top + k] = sh_val[k];
            top_sum += sh_val[k];
        }
        const float norm = top_sum > 0.0f ? (1.0f / top_sum) : 1.0f;
        for (int k = 0; k < K_top; ++k) wts[(size_t)t * K_top + k] *= norm;
    }
}

// Group L1-hit entries by expert slot on device for strata::kernels::native_expert_grouped.
// Single block (256 threads), fast for T*K <= 4096.
__global__ void __launch_bounds__(256)
k_group_l1_entries(const int32_t* ids, const int32_t* slot_of, const uint8_t* base_ptr, size_t stride,
                   int T, int K_top, unsigned long long* grp_ptr, int32_t* grp_start,
                   int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok) {
    if (threadIdx.x != 0) return;
    const int total = T * K_top;
    // Map active experts in-place using simple sort over small arrays (T <= 512, K=8 => <=4096, decode T=1 => 8!)
    int ng = 0;
    int out_pos = 0;
    // Fast path for decode T == 1 (at most 8 unique experts!)
    if (T == 1) {
        for (int k = 0; k < K_top; ++k) {
            const int e = ids[k];
            const int s = slot_of ? slot_of[e] : e;
            if (s < 0) continue;
            grp_ptr[ng] = (unsigned long long)(base_ptr + (size_t)s * stride);
            grp_start[ng] = out_pos;
            ent_dst[out_pos] = k;
            ent_tok[out_pos] = 0;
            out_pos++;
            ng++;
        }
        grp_start[ng] = out_pos;
        *n_groups = ng;
        return;
    }
    // General path for prefill chunks (T > 1): group by slot id (0..255)
    for (int target_s = 0; target_s < 256; ++target_s) {
        int start = out_pos;
        for (int idx = 0; idx < total; ++idx) {
            const int e = ids[idx];
            const int s = slot_of ? slot_of[e] : e;
            if (s == target_s) {
                ent_dst[out_pos] = idx;
                ent_tok[out_pos] = idx / K_top;
                out_pos++;
            }
        }
        if (out_pos > start) {
            grp_ptr[ng] = (unsigned long long)(base_ptr + (size_t)target_s * stride);
            grp_start[ng] = start;
            ng++;
        }
    }
    grp_start[ng] = out_pos;
    *n_groups = ng;
}

// Scatter CPU-computed miss outputs back into eparts[miss_dst[i], :]
__global__ void k_scatter_cpu_misses(const float* cpu_out, const int32_t* miss_dst, float* eparts, int n_miss, int H) {
    const int i = blockIdx.x;
    const int dst = miss_dst[i];
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        eparts[(size_t)dst * H + d] = cpu_out[(size_t)i * H + d];
    }
}

// Shared expert SwiGLU: out[i] = silu(gate[i]) * up[i]
__global__ void k_swiglu(const float* gate, const float* up, float* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_silu(gate[i]) * up[i];
}

// Combine routed expert outputs (weighted sum over K_top) + gated shared expert + residual add into x.
// Grid: (T, H/256), Block: 256.
__global__ void k_moe_combine_add(float* x, const float* eparts, const float* ewts,
                                  const float* sh_y, const float* sh_gate, int T, int K_top, int H) {
    const int t = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= H) return;
    float sum = 0.0f;
    for (int k = 0; k < K_top; ++k) {
        sum = fmaf(ewts[(size_t)t * K_top + k], eparts[((size_t)t * K_top + k) * H + d], sum);
    }
    const float sg = d_sigm(sh_gate[t]);
    x[(size_t)t * H + d] += sum + sg * sh_y[(size_t)t * H + d];
}

} // namespace

Drama3Backbone::~Drama3Backbone() {
    for (void* p : gpu_allocs_) cudaFree(p);
    if (h_act_pin_) cudaFreeHost(h_act_pin_);
    if (h_cpu_out_pin_) cudaFreeHost(h_cpu_out_pin_);
    if (h_ids_pin_) cudaFreeHost(h_ids_pin_);
    if (h_hidden_pin_) cudaFreeHost(h_hidden_pin_);
    if (ev_route_) cudaEventDestroy(ev_route_);
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
}

bool Drama3Backbone::init(const Drama3Gguf& gguf, const Drama3Config& cfg, const EngineOptions& opt, std::string& err) {
    gguf_ = &gguf;
    cfg_ = cfg;
    opt_ = opt;
    max_ctx_ = opt.max_context;
    max_chunk_ = 128;
    audio_head_only_ = opt.audio_head_only;

    // Respect user's Q8_PACKED preference (off by default on 6GB cards to save 1.42 GiB VRAM)
    setenv("STRATA_Q8_PACKED", opt.q8_packed ? "1" : "0", 1);

    CK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_route_, cudaEventDisableTiming));
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS || cublasSetStream(cublas_, stream_) != CUBLAS_STATUS_SUCCESS) {
        err = "cublasCreate failed";
        return false;
    }

    auto gmalloc = [&](size_t bytes, bool zero = false) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("cudaMalloc OOM (" + std::to_string(bytes) + " B)");
        if (zero) CK(cudaMemset(p, 0, bytes));
        gpu_allocs_.push_back(p);
        return p;
    };

    auto upload_f32 = [&](const std::string& name, float add_bias = 0.0f, bool neg_exp = false) -> const float* {
        const GgufTensor& t = gguf.require(name);
        std::vector<float> h = gguf.read_all_f32(t, add_bias, neg_exp);
        size_t nb = h.size() * sizeof(float);
        float* d = static_cast<float*>(gmalloc(nb));
        CK(cudaMemcpy(d, h.data(), nb, cudaMemcpyHostToDevice));
        vram_dense_bytes_ += nb;
        return d;
    };

    auto upload_mat = [&](const std::string& name) -> Mat {
        const GgufTensor& t = gguf.require(name);
        Mat w;
        w.type = (int)t.type;
        w.n_in = (int)t.dims[0];
        w.n_out = (int)t.dims[1];
        if (!K::native_mmvq_supported(w.type)) {
            throw std::runtime_error("Unsupported dense matrix type for " + name + ": " + Drama3Gguf::type_name(t.type));
        }
        uint8_t* d = static_cast<uint8_t*>(gmalloc(t.n_bytes));
        CK(cudaMemcpy(d, gguf.data(t), t.n_bytes, cudaMemcpyHostToDevice));
        w.d = d;
        vram_dense_bytes_ += t.n_bytes;
        return w;
    };

    try {
        // Host-side zero-VRAM embeddings (saves 549 MiB + 160 MiB = 709 MiB VRAM!)
        const std::string root = "model_weights/model.language_model.";
        emb_tensor_ = &gguf.require(root + "embed_tokens.weight");
        code_emb_host_ = gguf.read_all_f32(gguf.require("model_weights/audio_decoder.codebook_embeddings.weight"));

        // 40-layer dense backbone weights
        layers_.resize((size_t)cfg.n_layers);
        for (int64_t l = 0; l < cfg.n_layers; ++l) {
            Layer& L = layers_[(size_t)l];
            const std::string p = root + "layers." + std::to_string(l) + ".";
            L.full_attn = cfg.is_full_attn(l);
            L.attn_norm = upload_f32(p + "input_layernorm.weight", 1.0f);
            L.post_norm = upload_f32(p + "post_attention_layernorm.weight", 1.0f);
            if (!L.full_attn) {
                L.qkv = upload_mat(p + "linear_attn.in_proj_qkv.weight");
                L.zg = upload_mat(p + "linear_attn.in_proj_z.weight");
                L.ssm_out = upload_mat(p + "linear_attn.out_proj.weight");
                L.alpha = upload_f32(p + "linear_attn.in_proj_a.weight");
                L.beta = upload_f32(p + "linear_attn.in_proj_b.weight");
                L.dt = upload_f32(p + "linear_attn.dt_bias");
                L.ssm_a = upload_f32(p + "linear_attn.A_log", 0.0f, true);
                L.conv = upload_f32(p + "linear_attn.conv1d.weight");
                L.ssm_norm = upload_f32(p + "linear_attn.norm.weight"); // NOT +1!

                size_t cb = (size_t)cfg.ssm_conv_channels * (cfg.ssm_d_conv - 1) * sizeof(float);
                size_t sb = (size_t)cfg.ssm_v_heads * cfg.ssm_state_size * cfg.ssm_state_size * sizeof(float);
                L.d_conv_hist = static_cast<float*>(gmalloc(cb, true));
                L.d_ssm_state = static_cast<float*>(gmalloc(sb, true));
                vram_kv_state_bytes_ += cb + sb;
            } else {
                L.wq = upload_mat(p + "self_attn.q_proj.weight");
                L.wk = upload_mat(p + "self_attn.k_proj.weight");
                L.wv = upload_mat(p + "self_attn.v_proj.weight");
                L.wo = upload_mat(p + "self_attn.o_proj.weight");
                L.q_norm = upload_f32(p + "self_attn.q_norm.weight", 1.0f);
                L.k_norm = upload_f32(p + "self_attn.k_norm.weight", 1.0f);

                size_t kvb = (size_t)cfg.n_head_kv * max_ctx_ * cfg.head_dim * sizeof(__half);
                L.d_k_cache = static_cast<__half*>(gmalloc(kvb, true));
                L.d_v_cache = static_cast<__half*>(gmalloc(kvb, true));
                vram_kv_state_bytes_ += 2 * kvb;
            }
            L.n_expert = (int)gguf.require(p + "mlp.gate.weight").dims[1];
            L.router = upload_f32(p + "mlp.gate.weight");
            L.sh_gate_inp = upload_f32(p + "mlp.shared_expert_gate.weight");
            L.sh_gate = upload_mat(p + "mlp.shared_expert.gate_proj.weight");
            L.sh_up = upload_mat(p + "mlp.shared_expert.up_proj.weight");
            L.sh_down = upload_mat(p + "mlp.shared_expert.down_proj.weight");
        }
        d_out_norm_ = upload_f32(root + "norm.weight", 1.0f);

        // Audio-only 4097-row LM head ([EOS=248046, semantic=248099..252194]) saves 540 MiB VRAM & speeds up LM head 60x!
        {
            const GgufTensor& t = gguf.require("model_weights/lm_head.weight");
            const int n_in = (int)t.dims[0];
            const size_t rb = Drama3Gguf::type_row_bytes(t.type, n_in);
            const uint8_t* src = gguf.data(t);
            const bool already_compact = ((int)t.dims[1] == 1 + cfg.codebook_size);
            if (already_compact) audio_head_only_ = true;
            const int n_out = audio_head_only_ ? (1 + cfg.codebook_size) : (int)t.dims[1];
            std::vector<uint8_t> sub((size_t)n_out * rb);
            if (audio_head_only_ && !already_compact) {
                std::memcpy(sub.data(), src + (size_t)cfg.eos_token_id * rb, rb);
                std::memcpy(sub.data() + rb, src + (size_t)cfg.semantic_begin * rb, (size_t)cfg.codebook_size * rb);
            } else {
                std::memcpy(sub.data(), src, sub.size());
            }
            uint8_t* d = static_cast<uint8_t*>(gmalloc(sub.size()));
            CK(cudaMemcpy(d, sub.data(), sub.size(), cudaMemcpyHostToDevice));
            lm_head_ = Mat{d, (int)t.type, n_in, n_out};
            vram_lm_head_bytes_ = sub.size();
        }

        // Scratch allocations for chunk up to max_chunk_
        const size_t T = (size_t)max_chunk_;
        const size_t H = (size_t)cfg.hidden_size;
        const size_t Kp = (size_t)cfg.top_k;
        const size_t C = (size_t)cfg.ssm_conv_channels;
        const size_t ZV = (size_t)cfg.ssm_value_dim;
        const size_t QD = (size_t)(cfg.n_head * cfg.head_dim);
        const size_t KVD = (size_t)(cfg.n_head_kv * cfg.head_dim);
        const size_t SFF = (size_t)cfg.shared_ff;

        d_x_ = static_cast<float*>(gmalloc(T * H * 4));
        d_h_ = static_cast<float*>(gmalloc(T * H * 4));
        d_y_ = static_cast<float*>(gmalloc(T * H * 4));
        d_qkv_ = static_cast<float*>(gmalloc(T * C * 4));
        d_hc_ = static_cast<float*>(gmalloc(T * C * 4));
        d_z_ = static_cast<float*>(gmalloc(T * ZV * 4));
        d_alpha_ = static_cast<float*>(gmalloc(T * cfg.ssm_v_heads * 4));
        d_beta_ = static_cast<float*>(gmalloc(T * cfg.ssm_v_heads * 4));
        d_gdn_y_ = static_cast<float*>(gmalloc(T * ZV * 4));
        d_qg_ = static_cast<float*>(gmalloc(T * 2 * QD * 4));
        d_q_ = static_cast<float*>(gmalloc(T * QD * 4));
        d_gate_ = static_cast<float*>(gmalloc(T * QD * 4));
        d_k_ = static_cast<float*>(gmalloc(T * KVD * 4));
        d_v_ = static_cast<float*>(gmalloc(T * KVD * 4));
        d_att_ = static_cast<float*>(gmalloc(T * QD * 4));
        d_rlogits_ = static_cast<float*>(gmalloc(T * cfg.n_expert * 4));
        d_ewts_ = static_cast<float*>(gmalloc(T * Kp * 4));
        d_eparts_ = static_cast<float*>(gmalloc(T * Kp * H * 4));
        d_moe_out_ = static_cast<float*>(gmalloc(T * H * 4));
        d_sg_ = static_cast<float*>(gmalloc(T * SFF * 4));
        d_su_ = static_cast<float*>(gmalloc(T * SFF * 4));
        d_sh_ = static_cast<float*>(gmalloc(T * SFF * 4));
        d_sy_ = static_cast<float*>(gmalloc(T * H * 4));
        d_sgate_ = static_cast<float*>(gmalloc(T * 4));
        d_hidden_last_ = static_cast<float*>(gmalloc(H * 4));
        d_logits_ = static_cast<float*>(gmalloc((size_t)lm_head_.n_out * 4));

        const int max_in = (int)std::max<size_t>({H, ZV, QD, SFF});
        d_xq8_ = gmalloc(K::native_q8_1_bytes((int)H, 1) * T);
        d_q8_ = gmalloc(K::native_q8_1_bytes(max_in, 1) * T);
        d_escr_ = gmalloc(K::native_expert_scratch_bytes((int64_t)(T * Kp), cfg.moe_ff));

        d_ids_ = static_cast<int32_t*>(gmalloc(T * Kp * sizeof(int32_t)));
        d_grp_ptr_ = static_cast<unsigned long long*>(gmalloc((cfg.n_expert + 1) * sizeof(unsigned long long)));
        d_grp_start_ = static_cast<int32_t*>(gmalloc((cfg.n_expert + 1) * sizeof(int32_t)));
        d_n_groups_ = static_cast<int32_t*>(gmalloc(sizeof(int32_t)));
        d_ent_dst_ = static_cast<int32_t*>(gmalloc(T * Kp * sizeof(int32_t)));
        d_ent_tok_ = static_cast<int32_t*>(gmalloc(T * Kp * sizeof(int32_t)));
        d_miss_dst_ = static_cast<int32_t*>(gmalloc(T * Kp * sizeof(int32_t)));
        d_cpu_eparts_ = static_cast<float*>(gmalloc(T * Kp * H * 4));

        CK(cudaHostAlloc(&h_act_pin_, T * H * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_cpu_out_pin_, T * Kp * H * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_ids_pin_, T * Kp * sizeof(int32_t), cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_hidden_pin_, T * H * 4, cudaHostAllocDefault));

        // Initialize 3-tier MoE expert manager
        if (!tier_.init(gguf, cfg, opt, stream_, err)) return false;

        std::fprintf(stderr, "[strata-tts] Backbone ready: dense=%.2f GiB, lm_head=%.2f MiB (%d rows), "
                             "KV+GDN=%.2f MiB, host-embed=ON (-709 MiB VRAM)\n",
                     (double)vram_dense_bytes_ / (1 << 30), (double)vram_lm_head_bytes_ / (1 << 20),
                     lm_head_.n_out, (double)vram_kv_state_bytes_ / (1 << 20));
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

void Drama3Backbone::reset() {
    for (auto& L : layers_) {
        if (!L.full_attn) {
            CK(cudaMemsetAsync(L.d_conv_hist, 0, (size_t)cfg_.ssm_conv_channels * (cfg_.ssm_d_conv - 1) * 4, stream_));
            CK(cudaMemsetAsync(L.d_ssm_state, 0, (size_t)cfg_.ssm_v_heads * cfg_.ssm_state_size * cfg_.ssm_state_size * 4, stream_));
        } else {
            const size_t kvb = (size_t)cfg_.n_head_kv * max_ctx_ * cfg_.head_dim * sizeof(__half);
            CK(cudaMemsetAsync(L.d_k_cache, 0, kvb, stream_));
            CK(cudaMemsetAsync(L.d_v_cache, 0, kvb, stream_));
        }
    }
    CK(cudaStreamSynchronize(stream_));
    pos_ = 0;
    decode_steps_ = 0;
}

void Drama3Backbone::embed_frames_host(const std::vector<Drama3Frame>& frames, std::vector<float>& out_f32) const {
    const size_t H = (size_t)cfg_.hidden_size;
    out_f32.resize(frames.size() * H);
    const float scale = 1.0f / std::sqrt(1.0f + (float)cfg_.vq_backbone_codebooks);
    for (size_t i = 0; i < frames.size(); ++i) {
        float* dst = out_f32.data() + i * H;
        const int32_t tok = frames[i][0];
        gguf_->dequant_row_f32(*emb_tensor_, tok, dst);
        if (cfg_.is_semantic(tok)) {
            // Mix residual codebook 1..vq_backbone_codebooks (for Drama-3: book 1 = frame[2])
            for (int64_t book = 1; book < 1 + cfg_.vq_backbone_codebooks; ++book) {
                const int32_t code = frames[i][(size_t)(book + 1)];
                const float* ce = code_emb_host_.data() + ((size_t)book * (size_t)cfg_.codebook_size + (size_t)code) * H;
                for (size_t d = 0; d < H; ++d) dst[d] += ce[d];
            }
            for (size_t d = 0; d < H; ++d) dst[d] *= scale;
        }
    }
}

inline void quantize_q8_1_tiled(const float* x, void* x_q8_1, int n_in, int T, cudaStream_t st) {
    const size_t q8_stride = K::native_q8_1_bytes(n_in, 1);
    for (int off = 0; off < T; off += 8) {
        const int nc = std::min(8, T - off);
        K::native_quantize_q8_1(x + (size_t)off * n_in, static_cast<uint8_t*>(x_q8_1) + (size_t)off * q8_stride, n_in, nc, st);
    }
}

void Drama3Backbone::mm_q8(const Mat& w, const void* x_q8_1, float* y, int T) {
    // strata::kernels::native_mmvq supports ncols 1..8 per launch; tile over T in chunks of 8.
    const size_t q8_stride = K::native_q8_1_bytes(w.n_in, 1);
    for (int off = 0; off < T; off += 8) {
        const int nc = std::min(8, T - off);
        K::native_mmvq(w.type, w.d, static_cast<const uint8_t*>(x_q8_1) + (size_t)off * q8_stride,
                       y + (size_t)off * w.n_out, w.n_in, w.n_out, nc, stream_);
    }
}

void Drama3Backbone::mm_f32_rows(const float* W_d, const float* x_d, float* y_d, int n_in, int n_out, int T) {
    // W_d is row-major [n_out, n_in] -> col-major [n_in, n_out]. x_d is row-major [T, n_in] -> col-major [n_in, T].
    // y_d is row-major [T, n_out] -> col-major [n_out, T] = W_d^T * x_d.
    const float one = 1.0f, zero = 0.0f;
    cublasSgemm(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &one, W_d, n_in, x_d, n_in, &zero, y_d, n_out);
}

void Drama3Backbone::run_tokens(const float* host_emb, int T, float* host_hidden_out, bool is_prefill) {
    const int H = (int)cfg_.hidden_size;
    const int Kp = (int)cfg_.top_k;
    const int HK = (int)cfg_.ssm_k_heads;
    const int HV = (int)cfg_.ssm_v_heads;
    const int C = (int)cfg_.ssm_conv_channels;
    const int ZV = (int)cfg_.ssm_value_dim;
    const int NH = (int)cfg_.n_head;
    const int NKV = (int)cfg_.n_head_kv;
    const int D = (int)cfg_.head_dim;
    const int SFF = (int)cfg_.shared_ff;

    CK(cudaMemcpyAsync(d_x_, host_emb, (size_t)T * H * 4, cudaMemcpyHostToDevice, stream_));

    std::vector<int32_t> miss_toks, miss_exps, miss_dsts;
    miss_toks.reserve((size_t)(T * Kp));
    miss_exps.reserve((size_t)(T * Kp));
    miss_dsts.reserve((size_t)(T * Kp));

    for (int l = 0; l < (int)cfg_.n_layers; ++l) {
        Layer& L = layers_[(size_t)l];
        k_rmsnorm<<<T, kThreads, 0, stream_>>>(d_x_, L.attn_norm, d_h_, H, cfg_.rms_eps);
        quantize_q8_1_tiled(d_h_, d_xq8_, H, T, stream_);

        if (!L.full_attn) {
            mm_q8(L.qkv, d_xq8_, d_qkv_, T);
            mm_q8(L.zg, d_xq8_, d_z_, T);
            mm_f32_rows(L.alpha, d_h_, d_alpha_, H, HV, T);
            mm_f32_rows(L.beta, d_h_, d_beta_, H, HV, T);
            k_gdn_ab_epilogue<<<(HV * T + 255) / 256, 256, 0, stream_>>>(d_alpha_, d_beta_, L.dt, L.ssm_a, HV, T);
            k_gdn_conv_l2<<<C / 128, 128, 0, stream_>>>(L.d_conv_hist, d_qkv_, L.conv, d_hc_, C, 2 * HK, cfg_.rms_eps, T);
            k_gdn_recurrence<<<HV, dim3(128, 4), 0, stream_>>>(L.d_ssm_state, d_hc_, C, d_alpha_, d_beta_,
                                                               d_z_, L.ssm_norm, cfg_.rms_eps, d_gdn_y_, HK, HV, T);
            quantize_q8_1_tiled(d_gdn_y_, d_q8_, ZV, T, stream_);
            mm_q8(L.ssm_out, d_q8_, d_y_, T);
        } else {
            mm_q8(L.wq, d_xq8_, d_qg_, T);
            mm_q8(L.wk, d_xq8_, d_k_, T);
            mm_q8(L.wv, d_xq8_, d_v_, T);
            k_qk_norm_rope_kv_write<<<dim3(NH + NKV, T), 256, 0, stream_>>>(
                d_qg_, d_k_, d_v_, L.q_norm, L.k_norm, d_q_, d_gate_,
                L.d_k_cache, L.d_v_cache, NH, NKV, D, (int)cfg_.n_rot, cfg_.rope_theta, cfg_.rms_eps, (int)pos_, max_ctx_);
            k_gqa_attn_gated<<<dim3(NH, T), 256, 0, stream_>>>(
                d_q_, d_gate_, L.d_k_cache, L.d_v_cache, d_att_, NH, NKV, D, (int)pos_, max_ctx_);
            quantize_q8_1_tiled(d_att_, d_q8_, NH * D, T, stream_);
            mm_q8(L.wo, d_q8_, d_y_, T);
        }

        // Residual add + post-attention RMSNorm
        k_add_inplace<<<((int64_t)T * H + 255) / 256, 256, 0, stream_>>>(d_x_, d_y_, (int64_t)T * H);
        k_rmsnorm<<<T, kThreads, 0, stream_>>>(d_x_, L.post_norm, d_h_, H, cfg_.rms_eps);
        quantize_q8_1_tiled(d_h_, d_xq8_, H, T, stream_);

        // Router & shared expert gate
        const int NE = L.n_expert;
        mm_f32_rows(L.router, d_h_, d_rlogits_, H, NE, T);
        mm_f32_rows(L.sh_gate_inp, d_h_, d_sgate_, H, 1, T);
        k_router_topk<<<T, 256, 0, stream_>>>(d_rlogits_, d_ids_, d_ewts_, NE, Kp);

        const auto& LS = tier_.layer(l);
        if (tier_.all_in_vram() || LS.vram_slots == NE) {
            // Fast all-GPU path
            k_group_l1_entries<<<1, 256, 0, stream_>>>(d_ids_, nullptr, LS.d_slots, LS.stride, T, Kp,
                                                       d_grp_ptr_, d_grp_start_, d_n_groups_, d_ent_dst_, d_ent_tok_);
            K::native_expert_grouped(LS.layout, d_grp_ptr_, d_grp_start_, d_n_groups_, d_ent_dst_, d_ent_tok_,
                                     std::min<int64_t>((int64_t)T * Kp, NE), (int64_t)T * Kp,
                                     d_xq8_, d_escr_, d_eparts_, stream_);
            tier_.add_l1_hits((int64_t)T * Kp);
            // Shared expert
            mm_q8(L.sh_gate, d_xq8_, d_sg_, T);
            mm_q8(L.sh_up, d_xq8_, d_su_, T);
            k_swiglu<<<((int64_t)T * SFF + 255) / 256, 256, 0, stream_>>>(d_sg_, d_su_, d_sh_, (int64_t)T * SFF);
            quantize_q8_1_tiled(d_sh_, d_q8_, SFF, T, stream_);
            mm_q8(L.sh_down, d_q8_, d_sy_, T);
        } else {
            // TRUE IN-LAYER HYBRID OVERLAP (GPU L1-hit + Shared Expert concurrent with CPU L2/L3 misses):
            // 1. Async D2H copy of tiny routed IDs (32 B) + activation (8 KB for T=1)
            CK(cudaMemcpyAsync(h_ids_pin_, d_ids_, (size_t)T * Kp * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CK(cudaMemcpyAsync(h_act_pin_, d_h_, (size_t)T * H * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            CK(cudaEventRecord(ev_route_, stream_));

            // 2. Enqueue GPU L1-hit experts AND Shared Expert IMMEDIATELY on stream (runs concurrently with CPU!)
            if (LS.vram_slots > 0) {
                k_group_l1_entries<<<1, 256, 0, stream_>>>(d_ids_, LS.d_slot_of, LS.d_slots, LS.stride, T, Kp,
                                                           d_grp_ptr_, d_grp_start_, d_n_groups_, d_ent_dst_, d_ent_tok_);
                K::native_expert_grouped(LS.layout, d_grp_ptr_, d_grp_start_, d_n_groups_, d_ent_dst_, d_ent_tok_,
                                         std::min<int64_t>((int64_t)T * Kp, (int64_t)LS.vram_slots), (int64_t)T * Kp,
                                         d_xq8_, d_escr_, d_eparts_, stream_);
            }
            mm_q8(L.sh_gate, d_xq8_, d_sg_, T);
            mm_q8(L.sh_up, d_xq8_, d_su_, T);
            k_swiglu<<<((int64_t)T * SFF + 255) / 256, 256, 0, stream_>>>(d_sg_, d_su_, d_sh_, (int64_t)T * SFF);
            quantize_q8_1_tiled(d_sh_, d_q8_, SFF, T, stream_);
            mm_q8(L.sh_down, d_q8_, d_sy_, T);

            // 3. Wait ONLY for the tiny route+activation DMA, then run L1-miss experts on CPU in parallel with GPU!
            CK(cudaEventSynchronize(ev_route_));
            tier_.record_routes(l, h_ids_pin_, T * Kp);

            miss_toks.clear();
            miss_exps.clear();
            miss_dsts.clear();
            const int total_ent = T * Kp;
            for (int idx = 0; idx < total_ent; ++idx) {
                const int e = h_ids_pin_[idx];
                if (LS.slot_of_vram[(size_t)e] < 0) {
                    miss_toks.push_back(idx / Kp);
                    miss_exps.push_back(e);
                    miss_dsts.push_back(idx);
                }
            }
            const int n_miss = (int)miss_exps.size();
            tier_.add_l1_hits((int64_t)(total_ent - n_miss));

            if (n_miss > 0) {
                // Output index i writes to h_cpu_out_pin_[i * H]
                std::vector<int32_t> local_dsts((size_t)n_miss);
                for (int i = 0; i < n_miss; ++i) local_dsts[(size_t)i] = i;
                tier_.run_cpu_misses(l, T, h_act_pin_, miss_toks.data(), miss_exps.data(),
                                     local_dsts.data(), n_miss, h_cpu_out_pin_);
                CK(cudaMemcpyAsync(d_cpu_eparts_, h_cpu_out_pin_, (size_t)n_miss * H * sizeof(float),
                                   cudaMemcpyHostToDevice, stream_));
                CK(cudaMemcpyAsync(d_miss_dst_, miss_dsts.data(), (size_t)n_miss * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_));
                k_scatter_cpu_misses<<<n_miss, 256, 0, stream_>>>(d_cpu_eparts_, d_miss_dst_, d_eparts_, n_miss, H);
            }
        }

        // Combine routed + shared + residual
        k_moe_combine_add<<<dim3(T, (H + 255) / 256), 256, 0, stream_>>>(
            d_x_, d_eparts_, d_ewts_, d_sy_, d_sgate_, T, Kp, H);
    }

    // Final RMSNorm (+1 folded at load)
    k_rmsnorm<<<T, kThreads, 0, stream_>>>(d_x_, d_out_norm_, d_h_, H, cfg_.rms_eps);
    CK(cudaMemcpyAsync(d_hidden_last_, d_h_ + (size_t)(T - 1) * H, (size_t)H * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    if (host_hidden_out) {
        CK(cudaMemcpyAsync(h_hidden_pin_, d_h_, (size_t)T * H * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CK(cudaStreamSynchronize(stream_));
        std::memcpy(host_hidden_out, h_hidden_pin_, (size_t)T * H * sizeof(float));
    }

    pos_ += T;
    if (!tier_.all_in_vram()) {
        if (is_prefill) {
            // Rebalance immediately after prefill to promote the speaker/prompt's hottest experts into L1 VRAM!
            tier_.rebalance(std::min(opt_.vram_slots, 16), stream_);
        } else {
            decode_steps_++;
            if (opt_.rebalance_every > 0 && (decode_steps_ % opt_.rebalance_every) == 0) {
                tier_.rebalance(opt_.rebalance_max_swaps, stream_);
            }
        }
    }
}

void Drama3Backbone::prefill(const std::vector<float>& embeddings_f32, int T, std::vector<float>& hidden_out_f32) {
    const size_t H = (size_t)cfg_.hidden_size;
    hidden_out_f32.resize((size_t)T * H);
    int done = 0;
    while (done < T) {
        const int chunk = std::min(max_chunk_, T - done);
        run_tokens(embeddings_f32.data() + (size_t)done * H, chunk, hidden_out_f32.data() + (size_t)done * H, true);
        done += chunk;
    }
}

void Drama3Backbone::step(const float* embedding_f32, float* hidden_out_f32) {
    run_tokens(embedding_f32, 1, hidden_out_f32, false);
}

void Drama3Backbone::lm_head_from_last(std::vector<float>& logits_out_4097) {
    const int H = (int)cfg_.hidden_size;
    K::native_quantize_q8_1(d_hidden_last_, d_xq8_, H, 1, stream_);
    mm_q8(lm_head_, d_xq8_, d_logits_, 1);
    const int n_out = lm_head_.n_out;
    std::vector<float> raw((size_t)n_out);
    CK(cudaMemcpyAsync(raw.data(), d_logits_, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CK(cudaStreamSynchronize(stream_));
    if (audio_head_only_) {
        logits_out_4097 = std::move(raw);
    } else {
        logits_out_4097.resize((size_t)(1 + cfg_.codebook_size));
        logits_out_4097[0] = raw[(size_t)cfg_.eos_token_id];
        std::memcpy(logits_out_4097.data() + 1, raw.data() + cfg_.semantic_begin, (size_t)cfg_.codebook_size * sizeof(float));
    }
}

BackboneSnapshot Drama3Backbone::capture_snapshot() const {
    BackboneSnapshot snap;
    snap.pos = pos_;
    snap.last_hidden.resize((size_t)cfg_.hidden_size);
    CK(cudaMemcpyAsync(snap.last_hidden.data(), d_hidden_last_, (size_t)cfg_.hidden_size * sizeof(float),
                       cudaMemcpyDeviceToHost, stream_));

    const size_t conv_b = (size_t)cfg_.ssm_conv_channels * (cfg_.ssm_d_conv - 1) * sizeof(float);
    const size_t ssm_b = (size_t)cfg_.ssm_v_heads * cfg_.ssm_state_size * cfg_.ssm_state_size * sizeof(float);
    const size_t kv_head_b = (size_t)pos_ * cfg_.head_dim * sizeof(__half);

    size_t gdn_tot = 0, kv_tot = 0;
    for (const auto& L : layers_) {
        if (!L.full_attn) gdn_tot += conv_b + ssm_b;
        else kv_tot += 2 * (size_t)cfg_.n_head_kv * kv_head_b;
    }
    snap.gdn_blob.resize(gdn_tot);
    snap.kv_blob.resize(kv_tot);

    size_t goff = 0, koff = 0;
    for (const auto& L : layers_) {
        if (!L.full_attn) {
            CK(cudaMemcpyAsync(snap.gdn_blob.data() + goff, L.d_conv_hist, conv_b, cudaMemcpyDeviceToHost, stream_));
            goff += conv_b;
            CK(cudaMemcpyAsync(snap.gdn_blob.data() + goff, L.d_ssm_state, ssm_b, cudaMemcpyDeviceToHost, stream_));
            goff += ssm_b;
        } else {
            for (int h = 0; h < (int)cfg_.n_head_kv; ++h) {
                CK(cudaMemcpyAsync(snap.kv_blob.data() + koff, L.d_k_cache + (size_t)h * max_ctx_ * cfg_.head_dim,
                                   kv_head_b, cudaMemcpyDeviceToHost, stream_));
                koff += kv_head_b;
                CK(cudaMemcpyAsync(snap.kv_blob.data() + koff, L.d_v_cache + (size_t)h * max_ctx_ * cfg_.head_dim,
                                   kv_head_b, cudaMemcpyDeviceToHost, stream_));
                koff += kv_head_b;
            }
        }
    }
    CK(cudaStreamSynchronize(stream_));
    return snap;
}

void Drama3Backbone::restore_snapshot(const BackboneSnapshot& snap) {
    pos_ = snap.pos;
    CK(cudaMemcpyAsync(d_hidden_last_, snap.last_hidden.data(), (size_t)cfg_.hidden_size * sizeof(float),
                       cudaMemcpyHostToDevice, stream_));
    const size_t conv_b = (size_t)cfg_.ssm_conv_channels * (cfg_.ssm_d_conv - 1) * sizeof(float);
    const size_t ssm_b = (size_t)cfg_.ssm_v_heads * cfg_.ssm_state_size * cfg_.ssm_state_size * sizeof(float);
    const size_t kv_head_b = (size_t)pos_ * cfg_.head_dim * sizeof(__half);

    size_t goff = 0, koff = 0;
    for (auto& L : layers_) {
        if (!L.full_attn) {
            CK(cudaMemcpyAsync(L.d_conv_hist, snap.gdn_blob.data() + goff, conv_b, cudaMemcpyHostToDevice, stream_));
            goff += conv_b;
            CK(cudaMemcpyAsync(L.d_ssm_state, snap.gdn_blob.data() + goff, ssm_b, cudaMemcpyHostToDevice, stream_));
            goff += ssm_b;
        } else {
            for (int h = 0; h < (int)cfg_.n_head_kv; ++h) {
                CK(cudaMemcpyAsync(L.d_k_cache + (size_t)h * max_ctx_ * cfg_.head_dim, snap.kv_blob.data() + koff,
                                   kv_head_b, cudaMemcpyHostToDevice, stream_));
                koff += kv_head_b;
                CK(cudaMemcpyAsync(L.d_v_cache + (size_t)h * max_ctx_ * cfg_.head_dim, snap.kv_blob.data() + koff,
                                   kv_head_b, cudaMemcpyHostToDevice, stream_));
                koff += kv_head_b;
            }
        }
    }
    CK(cudaStreamSynchronize(stream_));
}

} // namespace strata_tts
