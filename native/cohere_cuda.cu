// Blood Whisperer: Zero-cuBLAS native CUDA BF16/W8A16 Tensor Core inference engine for Cohere Transcribe 2.0 (Nano & Full)
// Streams model.safetensors directly into GPU VRAM in small chunks (0 MB retained CPU weights).
// Uses custom Ampere WMMA BF16 Tensor Core GEMM + warp-reduced GEMV (eliminating ~450 MB cuBLAS/cuBLASLt RAM!).
// Exposes a clean C ABI consumed by Blood via extern service FFI.

#include <chrono>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "[cohere_cuda] CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        return -1; \
    } \
} while (0)

using bf16 = __nv_bfloat16;

// ---------------- Minimal Safetensors Header Parser ----------------

struct TensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_start = 0;
    uint64_t off_end = 0;
};

static void skip_ws(const char *s, size_t n, size_t &i) {
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
}

static bool parse_json_str(const char *s, size_t n, size_t &i, std::string &out) {
    skip_ws(s, n, i);
    if (i >= n || s[i] != '"') return false;
    i++;
    out.clear();
    while (i < n && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < n) {
            i++;
            out.push_back(s[i++]);
        } else {
            out.push_back(s[i++]);
        }
    }
    if (i >= n || s[i] != '"') return false;
    i++;
    return true;
}

static bool parse_json_u64(const char *s, size_t n, size_t &i, uint64_t &out) {
    skip_ws(s, n, i);
    if (i >= n || (s[i] < '0' || s[i] > '9')) return false;
    uint64_t v = 0;
    while (i < n && s[i] >= '0' && s[i] <= '9') {
        v = v * 10 + (uint64_t)(s[i] - '0');
        i++;
    }
    out = v;
    return true;
}

static void skip_json_val(const char *s, size_t n, size_t &i);

static void skip_json_val(const char *s, size_t n, size_t &i) {
    skip_ws(s, n, i);
    if (i >= n) return;
    if (s[i] == '"') {
        std::string tmp;
        parse_json_str(s, n, i, tmp);
    } else if (s[i] == '{') {
        i++;
        while (i < n) {
            skip_ws(s, n, i);
            if (i < n && s[i] == '}') { i++; break; }
            std::string k;
            if (!parse_json_str(s, n, i, k)) break;
            skip_ws(s, n, i);
            if (i < n && s[i] == ':') i++;
            skip_json_val(s, n, i);
            skip_ws(s, n, i);
            if (i < n && s[i] == ',') i++;
        }
    } else if (s[i] == '[') {
        i++;
        while (i < n) {
            skip_ws(s, n, i);
            if (i < n && s[i] == ']') { i++; break; }
            skip_json_val(s, n, i);
            skip_ws(s, n, i);
            if (i < n && s[i] == ',') i++;
        }
    } else {
        while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' && s[i] != '\r') i++;
    }
}

static bool parse_safetensors_header(
    const std::string &hdr,
    std::unordered_map<std::string, TensorMeta> &meta_map
) {
    const char *s = hdr.data();
    size_t n = hdr.size(), i = 0;
    skip_ws(s, n, i);
    if (i >= n || s[i] != '{') return false;
    i++;
    while (i < n) {
        skip_ws(s, n, i);
        if (i < n && s[i] == '}') { i++; break; }
        std::string key;
        if (!parse_json_str(s, n, i, key)) return false;
        skip_ws(s, n, i);
        if (i >= n || s[i] != ':') return false;
        i++;
        if (key == "__metadata__") {
            skip_json_val(s, n, i);
        } else {
            skip_ws(s, n, i);
            if (i >= n || s[i] != '{') return false;
            i++;
            TensorMeta m;
            while (i < n) {
                skip_ws(s, n, i);
                if (i < n && s[i] == '}') { i++; break; }
                std::string fk;
                if (!parse_json_str(s, n, i, fk)) return false;
                skip_ws(s, n, i);
                if (i >= n || s[i] != ':') return false;
                i++;
                if (fk == "dtype") {
                    if (!parse_json_str(s, n, i, m.dtype)) return false;
                } else if (fk == "shape") {
                    skip_ws(s, n, i);
                    if (i >= n || s[i] != '[') return false;
                    i++;
                    while (i < n) {
                        skip_ws(s, n, i);
                        if (i < n && s[i] == ']') { i++; break; }
                        uint64_t d = 0;
                        if (!parse_json_u64(s, n, i, d)) return false;
                        m.shape.push_back((int64_t)d);
                        skip_ws(s, n, i);
                        if (i < n && s[i] == ',') i++;
                    }
                } else if (fk == "data_offsets") {
                    skip_ws(s, n, i);
                    if (i >= n || s[i] != '[') return false;
                    i++;
                    if (!parse_json_u64(s, n, i, m.off_start)) return false;
                    skip_ws(s, n, i);
                    if (i >= n || s[i] != ',') return false;
                    i++;
                    if (!parse_json_u64(s, n, i, m.off_end)) return false;
                    skip_ws(s, n, i);
                    if (i < n && s[i] == ']') i++;
                } else {
                    skip_json_val(s, n, i);
                }
                skip_ws(s, n, i);
                if (i < n && s[i] == ',') i++;
            }
            meta_map[key] = std::move(m);
        }
        skip_ws(s, n, i);
        if (i < n && s[i] == ',') i++;
    }
    return true;
}

// ---------------- CUDA Kernels ----------------

__device__ __forceinline__ float bf16_to_f32(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f32_to_bf16(float x) { return __float2bfloat16(x); }

// RMSNorm: out[t, d] = weight[d] * (x[t, d] * rsqrt(mean(x[t]^2) + eps))
__global__ void k_rmsnorm(const bf16 *__restrict__ x, const bf16 *__restrict__ w, bf16 *__restrict__ out,
                          int rows, int cols, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    extern __shared__ float sh[];
    const bf16 *xr = x + (size_t)r * cols;
    bf16 *orow = out + (size_t)r * cols;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = bf16_to_f32(xr[c]);
        sum += v * v;
    }
    sh[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(sh[0] / (float)cols + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float norm_v = bf16_to_f32(xr[c]) * inv;
        // Match PyTorch: self.weight * hidden_states.to(bf16)
        bf16 h_bf = f32_to_bf16(norm_v);
        orow[c] = f32_to_bf16(bf16_to_f32(w[c]) * bf16_to_f32(h_bf));
    }
}

// Per-head QK RMSNorm + RoPE (rotate_half: first half / second half)
// x layout: [T, H, Dh] in-place -> also writes transposed [H, T, Dh] if out_htd != nullptr
__global__ void k_qk_norm_rope(const bf16 *__restrict__ in_thd, const bf16 *__restrict__ w,
                               bf16 *__restrict__ out_htd,
                               int T, int H, int Dh, int pos_offset, float theta, float eps, bool do_rope) {
    int idx = blockIdx.x; // 0 .. T*H - 1
    if (idx >= T * H) return;
    int t = idx / H;
    int h = idx % H;
    const bf16 *src = in_thd + ((size_t)t * H + h) * Dh;
    bf16 *dst = out_htd + ((size_t)h * T + t) * Dh;

    extern __shared__ float sh[]; // size >= Dh (head_dim <= 128)
    int tid = threadIdx.x;
    float v = (tid < Dh) ? bf16_to_f32(src[tid]) : 0.0f;
    sh[tid] = v * v;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(sh[0] / (float)Dh + eps);
    __syncthreads();
    if (tid < Dh) {
        bf16 h_bf = f32_to_bf16(v * inv);
        sh[tid] = bf16_to_f32(w[tid]) * bf16_to_f32(h_bf);
    }
    __syncthreads();
    if (tid < Dh) {
        float val = sh[tid];
        if (do_rope) {
            int half = Dh >> 1;
            int pair = (tid < half) ? tid : (tid - half);
            float inv_freq = powf(theta, -((float)(pair * 2) / (float)Dh));
            float angle = (float)(t + pos_offset) * inv_freq;
            float c = cosf(angle);
            float s = sinf(angle);
            if (tid < half) {
                float x1 = sh[tid];
                float x2 = sh[tid + half];
                val = x1 * c - x2 * s;
            } else {
                float x1 = sh[tid - half];
                float x2 = sh[tid];
                val = x2 * c + x1 * s;
            }
        }
        dst[tid] = f32_to_bf16(val);
    }
}

// Transpose [T, H, Dh] -> [H, T, Dh]
__global__ void k_thd_to_htd(const bf16 *__restrict__ src, bf16 *__restrict__ dst, int T, int H, int Dh) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * H * Dh;
    if (i >= total) return;
    int d = i % Dh;
    int tmp = i / Dh;
    int h = tmp % H;
    int t = tmp / H;
    dst[((size_t)h * T + t) * Dh + d] = src[i];
}

// Add bias to [rows, cols] in-place
__global__ void k_add_bias(bf16 *__restrict__ x, const bf16 *__restrict__ bias, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int c = i % cols;
    x[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(bias[c]));
}

// Residual add: y[i] = y[i] + scale * x[i]
__global__ void k_residual_add(bf16 *__restrict__ y, const bf16 *__restrict__ x, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = f32_to_bf16(bf16_to_f32(y[i]) + scale * bf16_to_f32(x[i]));
}

// SwiGLU with optional bias: out[r, c] = silu(gate[r, c] + bg[c]) * (up[r, c] + bu[c])
__global__ void k_swiglu(const bf16 *__restrict__ gate, const bf16 *__restrict__ bg,
                         const bf16 *__restrict__ up, const bf16 *__restrict__ bu,
                         bf16 *__restrict__ out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int c = i % cols;
    float g = bf16_to_f32(gate[i]) + (bg ? bf16_to_f32(bg[c]) : 0.0f);
    float u = bf16_to_f32(up[i]) + (bu ? bf16_to_f32(bu[c]) : 0.0f);
    float sg = g / (1.0f + expf(-g));
    out[i] = f32_to_bf16(sg * u);
}

// GLU for Conformer conv: in [T, 2*C] + bias [2*C] -> out [C, T] (channel-first for depthwise conv!)
__global__ void k_glu_to_ct(const bf16 *__restrict__ in_t2c, const bf16 *__restrict__ bias,
                            bf16 *__restrict__ out_ct, int T, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * C) return;
    int c = i % C;
    int t = i / C;
    const bf16 *row = in_t2c + (size_t)t * (2 * C);
    float a = bf16_to_f32(row[c]) + (bias ? bf16_to_f32(bias[c]) : 0.0f);
    float b = bf16_to_f32(row[c + C]) + (bias ? bf16_to_f32(bias[c + C]) : 0.0f);
    float v = a / (1.0f + expf(-b));
    out_ct[(size_t)c * T + t] = f32_to_bf16(v);
}

// Depthwise Conv1D (k=9, pad=4) + pre-folded BatchNorm1d + SiLU, transposing [C, T] -> [T, C]!
__global__ void k_dwconv1d_bn_silu_to_tc(
    const bf16 *__restrict__ in_ct,
    const bf16 *__restrict__ w_ck,
    const bf16 *__restrict__ b_c,
    const float *__restrict__ bn_scale,
    const float *__restrict__ bn_shift,
    bf16 *__restrict__ out_tc,
    int T, int C, int K
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * C) return;
    int c = i % C;
    int t = i / C;
    int pad = K >> 1;
    const bf16 *x_c = in_ct + (size_t)c * T;
    const bf16 *w = w_ck + (size_t)c * K;
    float acc = b_c ? bf16_to_f32(b_c[c]) : 0.0f;
    for (int k = 0; k < K; k++) {
        int ti = t + k - pad;
        if (ti >= 0 && ti < T) {
            acc += bf16_to_f32(x_c[ti]) * bf16_to_f32(w[k]);
        }
    }
    acc = acc * bn_scale[c] + bn_shift[c];
    float silu = acc / (1.0f + expf(-acc));
    out_tc[(size_t)t * C + c] = f32_to_bf16(silu);
}

// Conv2D layer 0: in [1, T_in, F_in] -> out [C_out, T_out, F_out], k=3, s=2, p=1 + bias + SiLU
__global__ void k_conv2d_in1_silu(
    const bf16 *__restrict__ in, const bf16 *__restrict__ w, const bf16 *__restrict__ b,
    bf16 *__restrict__ out, int T_in, int F_in, int C_out, int T_out, int F_out, int valid_t_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C_out * T_out * F_out;
    if (idx >= total) return;
    int fo = idx % F_out;
    int tmp = idx / F_out;
    int to = tmp % T_out;
    int co = tmp / T_out;
    if (to >= valid_t_out) { out[idx] = f32_to_bf16(0.0f); return; }
    float acc = bf16_to_f32(b[co]);
    const bf16 *wc = w + (size_t)co * 9;
    for (int kt = 0; kt < 3; kt++) {
        int ti = to * 2 + kt - 1;
        if (ti < 0 || ti >= T_in) continue;
        for (int kf = 0; kf < 3; kf++) {
            int fi = fo * 2 + kf - 1;
            if (fi < 0 || fi >= F_in) continue;
            acc += bf16_to_f32(in[(size_t)ti * F_in + fi]) * bf16_to_f32(wc[kt * 3 + kf]);
        }
    }
    out[idx] = f32_to_bf16(acc / (1.0f + expf(-acc)));
}

// Depthwise Conv2D: in [C, T_in, F_in] -> out [C, T_out, F_out], k=3, s=2, p=1 + bias (no act)
__global__ void k_dwconv2d_s2(
    const bf16 *__restrict__ in, const bf16 *__restrict__ w, const bf16 *__restrict__ b,
    bf16 *__restrict__ out, int C, int T_in, int F_in, int T_out, int F_out, int valid_t_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C * T_out * F_out;
    if (idx >= total) return;
    int fo = idx % F_out;
    int tmp = idx / F_out;
    int to = tmp % T_out;
    int c = tmp / T_out;
    if (to >= valid_t_out) { out[idx] = f32_to_bf16(0.0f); return; }
    float acc = bf16_to_f32(b[c]);
    const bf16 *xc = in + (size_t)c * T_in * F_in;
    const bf16 *wc = w + (size_t)c * 9;
    for (int kt = 0; kt < 3; kt++) {
        int ti = to * 2 + kt - 1;
        if (ti < 0 || ti >= T_in) continue;
        for (int kf = 0; kf < 3; kf++) {
            int fi = fo * 2 + kf - 1;
            if (fi < 0 || fi >= F_in) continue;
            acc += bf16_to_f32(xc[(size_t)ti * F_in + fi]) * bf16_to_f32(wc[kt * 3 + kf]);
        }
    }
    out[idx] = f32_to_bf16(acc);
}

// Pointwise Conv2D 1x1: in [C_in, N] -> out [C_out, N] + bias + SiLU (where N = T * F)
// Note: we compute via cuBLAS and apply bias + SiLU + valid_t mask here
__global__ void k_pw_bias_silu_mask(
    bf16 *__restrict__ x, const bf16 *__restrict__ b, int C, int T, int F, int valid_t
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C * T * F;
    if (idx >= total) return;
    int tmp = idx / F;
    int t = tmp % T;
    int c = tmp / T;
    if (t >= valid_t) { x[idx] = f32_to_bf16(0.0f); return; }
    float v = bf16_to_f32(x[idx]) + bf16_to_f32(b[c]);
    x[idx] = f32_to_bf16(v / (1.0f + expf(-v)));
}

// Transpose [C, T, F] -> [T, C * F]
__global__ void k_ctf_to_tcf(const bf16 *__restrict__ in, bf16 *__restrict__ out, int C, int T, int F) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C * T * F;
    if (idx >= total) return;
    int f = idx % F;
    int tmp = idx / F;
    int t = tmp % T;
    int c = tmp / T;
    out[(size_t)t * (C * F) + c * F + f] = in[idx];
}

// Multi-head attention (supports GQA, causal or bidirectional, optional encoder/key length)
// Q: [Hq, Tq, Dh], K: [Hkv, Tk, Dh], V: [Hkv, Tk, Dh] -> Out: [Tq, Hq * Dh]
// One block per (h, tq)
__global__ void k_attention(
    const bf16 *__restrict__ Q, const bf16 *__restrict__ K, const bf16 *__restrict__ V,
    bf16 *__restrict__ Out,
    int Hq, int Hkv, int Tq, int Tk, int Dh, float scale, bool causal, int q_pos_offset
) {
    int idx = blockIdx.x; // 0 .. Hq * Tq - 1
    if (idx >= Hq * Tq) return;
    int h = idx / Tq;
    int tq = idx % Tq;
    int hkv = h / (Hq / Hkv);

    const bf16 *q_vec = Q + ((size_t)h * Tq + tq) * Dh;
    const bf16 *k_mat = K + (size_t)hkv * Tk * Dh;
    const bf16 *v_mat = V + (size_t)hkv * Tk * Dh;
    bf16 *out_vec = Out + ((size_t)tq * Hq + h) * Dh;

    int max_k = causal ? min(Tk, q_pos_offset + tq + 1) : Tk;

    extern __shared__ float smem[]; // [blockDim.x] for reduction + [Dh] for acc + [Dh] for q_f32
    float *red = smem;
    float *q_sh = smem + blockDim.x;
    float *acc = q_sh + Dh;

    int tid = threadIdx.x;
    if (tid < Dh) {
        q_sh[tid] = bf16_to_f32(q_vec[tid]) * scale;
        acc[tid] = 0.0f;
    }
    __syncthreads();

    // Online softmax (FlashAttention-style in SRAM: O(1) memory, works for ANY Tk!)
    float m_val = -1e30f;
    float l_val = 0.0f;

    for (int tk = 0; tk < max_k; tk++) {
        const bf16 *k_vec = k_mat + (size_t)tk * Dh;
        float partial = (tid < Dh) ? (q_sh[tid] * bf16_to_f32(k_vec[tid])) : 0.0f;
        red[tid] = partial;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        float score = red[0];
        float m_new = fmaxf(m_val, score);
        float alpha = expf(m_val - m_new);
        float p = expf(score - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;
        if (tid < Dh) {
            acc[tid] = acc[tid] * alpha + p * bf16_to_f32(v_mat[(size_t)tk * Dh + tid]);
        }
        __syncthreads();
    }

    if (tid < Dh) {
        out_vec[tid] = f32_to_bf16((l_val > 0.0f) ? (acc[tid] / l_val) : 0.0f);
    }
}

// Append single step [Hkv, 1, Dh] into KV cache [Hkv, MaxT, Dh] at position `pos`
__global__ void k_kv_cache_write(
    const bf16 *__restrict__ src_h1d, bf16 *__restrict__ cache_hmd,
    int Hkv, int MaxT, int Dh, int pos
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Hkv * Dh) return;
    int d = i % Dh;
    int h = i / Dh;
    cache_hmd[((size_t)h * MaxT + pos) * Dh + d] = src_h1d[i];
}

// Attention reading from strided KV cache [Hkv, MaxT, Dh] with active length `Tk`
__global__ void k_attention_cached(
    const bf16 *__restrict__ Q, const bf16 *__restrict__ K_cache, const bf16 *__restrict__ V_cache,
    bf16 *__restrict__ Out,
    int Hq, int Hkv, int Tq, int Tk, int MaxT, int Dh, float scale
) {
    int idx = blockIdx.x; // 0 .. Hq * Tq - 1
    if (idx >= Hq * Tq) return;
    int h = idx / Tq;
    int tq = idx % Tq;
    int hkv = h / (Hq / Hkv);

    const bf16 *q_vec = Q + ((size_t)h * Tq + tq) * Dh;
    const bf16 *k_mat = K_cache + (size_t)hkv * MaxT * Dh;
    const bf16 *v_mat = V_cache + (size_t)hkv * MaxT * Dh;
    bf16 *out_vec = Out + ((size_t)tq * Hq + h) * Dh;

    extern __shared__ float smem[];
    float *red = smem;
    float *q_sh = smem + blockDim.x;
    float *acc = q_sh + Dh;

    int tid = threadIdx.x;
    if (tid < Dh) {
        q_sh[tid] = bf16_to_f32(q_vec[tid]) * scale;
        acc[tid] = 0.0f;
    }
    __syncthreads();

    float m_val = -1e30f;
    float l_val = 0.0f;
    for (int tk = 0; tk < Tk; tk++) {
        const bf16 *k_vec = k_mat + (size_t)tk * Dh;
        red[tid] = (tid < Dh) ? (q_sh[tid] * bf16_to_f32(k_vec[tid])) : 0.0f;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        float score = red[0];
        float m_new = fmaxf(m_val, score);
        float alpha = expf(m_val - m_new);
        float p = expf(score - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;
        if (tid < Dh) {
            acc[tid] = acc[tid] * alpha + p * bf16_to_f32(v_mat[(size_t)tk * Dh + tid]);
        }
        __syncthreads();
    }
    if (tid < Dh) {
        out_vec[tid] = f32_to_bf16((l_val > 0.0f) ? (acc[tid] / l_val) : 0.0f);
    }
}

// Argmax over vocab logits [V] (bf16)
__global__ void k_argmax(const bf16 *__restrict__ logits, int V, int *out_id) {
    extern __shared__ float smem[];
    float *sval = smem;
    int *sidx = (int *)(smem + blockDim.x);
    int tid = threadIdx.x;
    float best = -1e30f;
    int best_i = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        float v = bf16_to_f32(logits[i]);
        if (v > best) { best = v; best_i = i; }
    }
    sval[tid] = best;
    sidx[tid] = best_i;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s && sval[tid + s] > sval[tid]) {
            sval[tid] = sval[tid + s];
            sidx[tid] = sidx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) *out_id = sidx[0];
}

// ---------------- Zero-cuBLAS BF16 & W8A16 (INT8) Tensor Core GEMM & GEMV ----------------
// Replaces cublasGemmEx completely, saving ~450 MB CPU RAM (libcublasLt.so + heap fatbins).
// W8A16 per-row INT8 quantization halves VRAM weight footprint (~420 MB saved!) and ~1.7x speeds
// memory-bound M=1 autoregressive decoding while preserving exact FP32 accumulation precision.

struct LinW {
    const bf16 *w_bf16 = nullptr;
    const int8_t *w_i8 = nullptr;
    const float *scale = nullptr;
};

__global__ void k_gemv_nt_bf16(const bf16 *__restrict__ A, const bf16 *__restrict__ B,
                               bf16 *__restrict__ C, int N, int K) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    const bf16 *b_row = B + (size_t)n * K;
    float acc = 0.0f;
    if ((K & 7) == 0 && (((uintptr_t)A | (uintptr_t)b_row) & 15) == 0) {
        const uint4 *a4 = (const uint4 *)A;
        const uint4 *b4 = (const uint4 *)b_row;
        int k8 = K >> 3;
        for (int i = lane; i < k8; i += 32) {
            uint4 va = a4[i];
            uint4 vb = b4[i];
            const __nv_bfloat162 *pa = (const __nv_bfloat162 *)&va;
            const __nv_bfloat162 *pb = (const __nv_bfloat162 *)&vb;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 fa = __bfloat1622float2(pa[j]);
                float2 fb = __bfloat1622float2(pb[j]);
                acc = fmaf(fa.x, fb.x, acc);
                acc = fmaf(fa.y, fb.y, acc);
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc = fmaf(__bfloat162float(A[k]), __bfloat162float(b_row[k]), acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) C[n] = __float2bfloat16(acc);
}

__global__ void k_gemv_nt_w8a16(const bf16 *__restrict__ A, const int8_t *__restrict__ B,
                                const float *__restrict__ scale, bf16 *__restrict__ C, int N, int K) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    const int8_t *b_row = B + (size_t)n * K;
    float acc = 0.0f;
    if ((K & 7) == 0 && (((uintptr_t)A & 15) == 0) && (((uintptr_t)b_row & 7) == 0)) {
        const uint4 *a4 = (const uint4 *)A;
        const uint2 *b2 = (const uint2 *)b_row;
        int k8 = K >> 3;
        for (int i = lane; i < k8; i += 32) {
            uint4 va = a4[i];
            uint2 vb = b2[i];
            const __nv_bfloat162 *pa = (const __nv_bfloat162 *)&va;
            const int8_t *qb = (const int8_t *)&vb;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 fa = __bfloat1622float2(pa[j]);
                acc = fmaf(fa.x, (float)qb[j * 2], acc);
                acc = fmaf(fa.y, (float)qb[j * 2 + 1], acc);
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc = fmaf(__bfloat162float(A[k]), (float)b_row[k], acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) C[n] = __float2bfloat16(acc * scale[n]);
}

// Vectorized 64x64 tile BF16 Tensor Core GEMM: C [M, N] = A [M, K] @ B [N, K]^T (FP32 accum)
__global__ void k_gemm_nt_bf16_wmma64(const bf16 *__restrict__ A, const bf16 *__restrict__ B,
                                      bf16 *__restrict__ C, int M, int N, int K) {
    using namespace nvcuda;
    int m0 = blockIdx.y * 64;
    int n0 = blockIdx.x * 64;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wy = warp >> 1;
    int wx = warp & 1;

    __shared__ bf16 As[64][24];
    __shared__ bf16 Bs[64][24];
    __shared__ float Cs[4][16][16];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++)
            wmma::fill_fragment(acc[i][j], 0.0f);

    bf16 zero = __float2bfloat16(0.0f);
    int r = tid >> 1;
    int c0 = (tid & 1) << 3;
    bool vec_k = ((K & 7) == 0) && (((uintptr_t)A | (uintptr_t)B) & 15) == 0;

    for (int k0 = 0; k0 < K; k0 += 16) {
        if (vec_k && (m0 + r < M) && (k0 + c0 + 8 <= K)) {
            *(uint4 *)&As[r][c0] = *(const uint4 *)(A + (size_t)(m0 + r) * K + (k0 + c0));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                As[r][c0 + j] = (m0 + r < M && k0 + c0 + j < K)
                    ? A[(size_t)(m0 + r) * K + (k0 + c0 + j)] : zero;
            }
        }
        if (vec_k && (n0 + r < N) && (k0 + c0 + 8 <= K)) {
            *(uint4 *)&Bs[r][c0] = *(const uint4 *)(B + (size_t)(n0 + r) * K + (k0 + c0));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                Bs[r][c0 + j] = (n0 + r < N && k0 + c0 + j < K)
                    ? B[(size_t)(n0 + r) * K + (k0 + c0 + j)] : zero;
            }
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> af[2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> bf[2];
        wmma::load_matrix_sync(af[0], &As[wy * 32][0], 24);
        wmma::load_matrix_sync(af[1], &As[wy * 32 + 16][0], 24);
        wmma::load_matrix_sync(bf[0], &Bs[wx * 32][0], 24);
        wmma::load_matrix_sync(bf[1], &Bs[wx * 32 + 16][0], 24);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 2; j++)
                wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int nj = 0; nj < 2; nj++) {
            wmma::store_matrix_sync(&Cs[warp][0][0], acc[mi][nj], 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int e = lane; e < 256; e += 32) {
                int lr = e >> 4, lc = e & 15;
                int gm = m0 + wy * 32 + mi * 16 + lr;
                int gn = n0 + wx * 32 + nj * 16 + lc;
                if (gm < M && gn < N) {
                    C[(size_t)gm * N + gn] = __float2bfloat16(Cs[warp][lr][lc]);
                }
            }
            __syncwarp();
        }
    }
}

// Vectorized 64x64 tile W8A16 (INT8 weights) Tensor Core GEMM:
// C [M, N] = (A [M, K] @ B_i8 [N, K]^T) * scale[N]
// Note: integers in [-127, 127] convert to BF16 with ZERO rounding error, and scale[n] is applied once at store.
__global__ void k_gemm_nt_w8a16_wmma64(const bf16 *__restrict__ A, const int8_t *__restrict__ B,
                                       const float *__restrict__ scale, bf16 *__restrict__ C,
                                       int M, int N, int K) {
    using namespace nvcuda;
    int m0 = blockIdx.y * 64;
    int n0 = blockIdx.x * 64;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wy = warp >> 1;
    int wx = warp & 1;

    __shared__ bf16 As[64][24];
    __shared__ bf16 Bs[64][24];
    __shared__ float Cs[4][16][16];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++)
            wmma::fill_fragment(acc[i][j], 0.0f);

    bf16 zero = __float2bfloat16(0.0f);
    int r = tid >> 1;
    int c0 = (tid & 1) << 3;
    bool vec_a = ((K & 7) == 0) && (((uintptr_t)A & 15) == 0);
    bool vec_b = ((K & 7) == 0) && (((uintptr_t)B & 7) == 0);

    for (int k0 = 0; k0 < K; k0 += 16) {
        if (vec_a && (m0 + r < M) && (k0 + c0 + 8 <= K)) {
            *(uint4 *)&As[r][c0] = *(const uint4 *)(A + (size_t)(m0 + r) * K + (k0 + c0));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                As[r][c0 + j] = (m0 + r < M && k0 + c0 + j < K)
                    ? A[(size_t)(m0 + r) * K + (k0 + c0 + j)] : zero;
            }
        }
        if (vec_b && (n0 + r < N) && (k0 + c0 + 8 <= K)) {
            uint2 vb = *(const uint2 *)(B + (size_t)(n0 + r) * K + (k0 + c0));
            const int8_t *qb = (const int8_t *)&vb;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                Bs[r][c0 + j] = __float2bfloat16((float)qb[j]);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                Bs[r][c0 + j] = (n0 + r < N && k0 + c0 + j < K)
                    ? __float2bfloat16((float)B[(size_t)(n0 + r) * K + (k0 + c0 + j)]) : zero;
            }
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> af[2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> bf[2];
        wmma::load_matrix_sync(af[0], &As[wy * 32][0], 24);
        wmma::load_matrix_sync(af[1], &As[wy * 32 + 16][0], 24);
        wmma::load_matrix_sync(bf[0], &Bs[wx * 32][0], 24);
        wmma::load_matrix_sync(bf[1], &Bs[wx * 32 + 16][0], 24);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 2; j++)
                wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int nj = 0; nj < 2; nj++) {
            wmma::store_matrix_sync(&Cs[warp][0][0], acc[mi][nj], 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int e = lane; e < 256; e += 32) {
                int lr = e >> 4, lc = e & 15;
                int gm = m0 + wy * 32 + mi * 16 + lr;
                int gn = n0 + wx * 32 + nj * 16 + lc;
                if (gm < M && gn < N) {
                    C[(size_t)gm * N + gn] = __float2bfloat16(Cs[warp][lr][lc] * scale[gn]);
                }
            }
            __syncwarp();
        }
    }
}

// Row-major: C [M, N] = A [M, K] @ B [K, N] using 16x16x16 BF16 Tensor Cores (FP32 accum)
__global__ void k_gemm_nn_wmma(const bf16 *__restrict__ A, const bf16 *__restrict__ B,
                               bf16 *__restrict__ C, int M, int N, int K) {
    using namespace nvcuda;
    int m0 = blockIdx.y * 32;
    int n0 = blockIdx.x * 32;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int wy = warp >> 1;
    int wx = warp & 1;

    __shared__ bf16 As[32][24];
    __shared__ bf16 Bs[16][40];
    __shared__ float Cs[32][32];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    bf16 zero = __float2bfloat16(0.0f);
    for (int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (int i = tid; i < 512; i += 128) {
            int ar = i >> 4, ac = i & 15;
            As[ar][ac] = (m0 + ar < M && k0 + ac < K) ? A[(size_t)(m0 + ar) * K + (k0 + ac)] : zero;
            int br = i >> 5, bc = i & 31;
            Bs[br][bc] = (k0 + br < K && n0 + bc < N) ? B[(size_t)(k0 + br) * N + (n0 + bc)] : zero;
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> b_frag;
        wmma::load_matrix_sync(a_frag, &As[wy * 16][0], 24);
        wmma::load_matrix_sync(b_frag, &Bs[0][wx * 16], 40);
        wmma::mma_sync(acc, a_frag, b_frag, acc);
        __syncthreads();
    }

    wmma::store_matrix_sync(&Cs[wy * 16][wx * 16], acc, 32, wmma::mem_row_major);
    __syncthreads();
    #pragma unroll
    for (int i = tid; i < 1024; i += 128) {
        int r = i >> 5;
        int c = i & 31;
        if (m0 + r < M && n0 + c < N) {
            C[(size_t)(m0 + r) * N + (n0 + c)] = __float2bfloat16(Cs[r][c]);
        }
    }
}

// Row-major: C [M, N] = A [M, K] @ B^T (BF16 raw pointer overload — used for LM head)
static int gemm_nt(const bf16 *A, const bf16 *B, bf16 *C, int M, int N, int K) {
    if (M == 1) {
        k_gemv_nt_bf16<<<(N + 3) / 4, 128>>>(A, B, C, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        k_gemm_nt_bf16_wmma64<<<grid, 128>>>(A, B, C, M, N, K);
    }
    return 0;
}

// Row-major: C [M, N] = A [M, K] @ W^T (dispatches BF16 or W8A16 INT8 automatically!)
static int gemm_nt(const bf16 *A, const LinW &W, bf16 *C, int M, int N, int K) {
    if (W.w_i8) {
        if (M == 1) {
            k_gemv_nt_w8a16<<<(N + 3) / 4, 128>>>(A, W.w_i8, W.scale, C, N, K);
        } else {
            dim3 grid((N + 63) / 64, (M + 63) / 64);
            k_gemm_nt_w8a16_wmma64<<<grid, 128>>>(A, W.w_i8, W.scale, C, M, N, K);
        }
        return 0;
    }
    return gemm_nt(A, W.w_bf16, C, M, N, K);
}

// Row-major: C [M, N] = A [M, K] @ B [K, N]
static int gemm_nn(const bf16 *A, const bf16 *B, bf16 *C, int M, int N, int K) {
    dim3 grid((N + 31) / 32, (M + 31) / 32);
    k_gemm_nn_wmma<<<grid, 128>>>(A, B, C, M, N, K);
    return 0;
}

// ---------------- Model Weights Struct ----------------

struct EncLayerW {
    bf16 *norm_ff1, *ff1_gate_b, *ff1_up_b, *ff1_down_b;
    LinW ff1_gate_w, ff1_up_w, ff1_down_w;
    bf16 *norm_att, *o_b, *q_norm, *k_norm;
    LinW q_w, k_w, v_w, o_w;
    bf16 *norm_conv, *pw1_b, *dw_w, *dw_b, *pw2_b;
    LinW pw1_w, pw2_w;
    float *bn_scale, *bn_shift;
    bf16 *norm_ff2, *ff2_gate_b, *ff2_up_b, *ff2_down_b;
    LinW ff2_gate_w, ff2_up_w, ff2_down_w;
};

struct DecLayerW {
    bf16 *self_norm, *sq_norm, *sk_norm;
    LinW sq_w, sk_w, sv_w, so_w;
    bf16 *cross_norm, *cq_norm, *ck_norm;
    LinW cq_w, ck_w, cv_w, co_w;
    bf16 *ffn_norm;
    LinW fg_w, fu_w, fd_w;
};

struct CohereEngine {
    // Model hyperparams (auto-detected from safetensors shapes!)
    int enc_layers = 0;
    int enc_dim = 768;
    int enc_ff = 2304;
    int enc_heads = 8;
    int enc_head_dim = 96;
    int conv_kernel = 9;
    int sub_ch = 256;
    int dec_layers = 0;
    int dec_dim = 1024;
    int dec_ff = 3072;
    int dec_heads = 8;
    int dec_kv_heads = 4;
    int dec_head_dim = 128;
    int vocab_size = 16384;
    float rms_eps = 2.44140625e-10f;
    float rope_theta = 10000.0f;
    int use_int8 = 1;

    // Single contiguous GPU slab for all weights (BF16 + INT8 + scales) -> ZERO fragmentation!
    void *gpu_slab = nullptr;
    size_t gpu_slab_bytes = 0;
    float *gpu_bn_buf = nullptr;

    // Reusable single GPU scratch slab -> ZERO per-call cudaMalloc/cudaFree overhead!
    void *scratch_ptr = nullptr;
    size_t scratch_bytes = 0;

    // Host mel filterbank [128, 257] & Hann window [400] (only ~130 KB total!)
    std::vector<float> mel_fb;
    std::vector<float> hann_win;

    // Weight pointers into gpu_slab
    bf16 *conv0_w = nullptr, *conv0_b = nullptr;
    bf16 *conv2_w = nullptr, *conv2_b = nullptr;
    bf16 *conv3_w = nullptr, *conv3_b = nullptr;
    bf16 *conv5_w = nullptr, *conv5_b = nullptr;
    bf16 *conv6_w = nullptr, *conv6_b = nullptr;
    LinW pre_out_w;
    bf16 *pre_out_b = nullptr;
    bf16 *enc_final_norm = nullptr;
    LinW enc_bridge_w;
    bf16 *tok_emb = nullptr;
    bf16 *dec_final_norm = nullptr;

    std::vector<EncLayerW> enc;
    std::vector<DecLayerW> dec;
};

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

// ---------------- CPU Mel Spectrogram (Exact match to CohereAsrFeatureExtractor) ----------------
// 512-point radix-2 FFT (real input -> 257 complex bins)
static void fft512(float *re, float *im) {
    const int N = 512;
    for (int i = 1, j = 0; i < N; i++) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
    }
    for (int len = 2; len <= N; len <<= 1) {
        float ang = -2.0f * 3.14159265358979323846f / (float)len;
        float wlen_r = cosf(ang), wlen_i = sinf(ang);
        for (int i = 0; i < N; i += len) {
            float wr = 1.0f, wi = 0.0f;
            int half = len >> 1;
            for (int j = 0; j < half; j++) {
                float u_r = re[i + j], u_i = im[i + j];
                float v_r = re[i + j + half] * wr - im[i + j + half] * wi;
                float v_i = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = u_r + v_r;
                im[i + j] = u_i + v_i;
                re[i + j + half] = u_r - v_r;
                im[i + j + half] = u_i - v_i;
                float nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}

static void extract_mel_features(
    const CohereEngine *eng,
    const float *pcm, int num_samples,
    std::vector<bf16> &out_bf16,
    int &out_total_frames,
    int &out_valid_frames
) {
    const int n_fft = 512, hop = 160, win_len = 400, n_mels = 128, n_bins = 257;
    const float preemph = 0.97f;
    const float log_guard = 1.0f / 16777216.0f; // 2^-24
    const float eps = 1e-5f;

    // 1. Preemphasis
    std::vector<float> sig(num_samples);
    if (num_samples > 0) sig[0] = pcm[0];
    for (int i = 1; i < num_samples; i++) {
        sig[i] = pcm[i] - preemph * pcm[i - 1];
    }

    // 2. Center-padded STFT (pad=256 on each side, zero-padded)
    int pad = n_fft / 2;
    int padded_len = num_samples + 2 * pad;
    int n_frames = (padded_len - n_fft) / hop + 1;
    int valid_frames = num_samples / hop; // (num_samples + 512 - 512) // 160
    if (valid_frames > n_frames) valid_frames = n_frames;
    if (valid_frames < 2) valid_frames = n_frames;

    int win_off = (n_fft - win_len) / 2; // 56
    std::vector<float> mel(n_frames * n_mels, 0.0f);
    float re[512], im[512], power[257];

    for (int t = 0; t < n_frames; t++) {
        int start = t * hop - pad;
        for (int i = 0; i < n_fft; i++) { re[i] = 0.0f; im[i] = 0.0f; }
        for (int w = 0; w < win_len; w++) {
            int si = start + win_off + w;
            float s = (si >= 0 && si < num_samples) ? sig[si] : 0.0f;
            re[win_off + w] = s * eng->hann_win[w];
        }
        fft512(re, im);
        for (int k = 0; k < n_bins; k++) {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }
        float *row = mel.data() + t * n_mels;
        for (int m = 0; m < n_mels; m++) {
            const float *fb_m = eng->mel_fb.data() + m * n_bins;
            float acc = 0.0f;
            for (int k = 0; k < n_bins; k++) acc += fb_m[k] * power[k];
            row[m] = logf(acc + log_guard);
        }
    }

    // 3. Per-mel-bin normalization over valid_frames (ddof=1)
    for (int m = 0; m < n_mels; m++) {
        double sum = 0.0;
        for (int t = 0; t < valid_frames; t++) sum += mel[t * n_mels + m];
        double mean = sum / (double)valid_frames;
        double var_sum = 0.0;
        for (int t = 0; t < valid_frames; t++) {
            double d = mel[t * n_mels + m] - mean;
            var_sum += d * d;
        }
        double denom = (valid_frames > 1) ? (double)(valid_frames - 1) : 1.0;
        float inv_std = 1.0f / (sqrtf((float)(var_sum / denom)) + eps);
        float mf = (float)mean;
        for (int t = 0; t < valid_frames; t++) {
            mel[t * n_mels + m] = (mel[t * n_mels + m] - mf) * inv_std;
        }
        for (int t = valid_frames; t < n_frames; t++) {
            mel[t * n_mels + m] = 0.0f;
        }
    }

    out_total_frames = n_frames;
    out_valid_frames = valid_frames;
    out_bf16.resize((size_t)n_frames * n_mels);
    for (size_t i = 0; i < out_bf16.size(); i++) {
        out_bf16[i] = __float2bfloat16(mel[i]);
    }
}

// ---------------- C ABI ----------------

// ---------------- Keep-awake ----------------
// An idle GPU drops to a few hundred MHz and needs ~300 ms of real work to clock back up, which used to
// cost more than the transcription itself. While the user is still talking we hold the clocks up with a
// single spinning thread: the driver sees a busy GPU, but almost no silicon is switching.

__global__ void k_spin(long long cycles) {
    long long t0 = clock64();
    while (clock64() - t0 < cycles) { }
}

static bool spin_and_wait(long long cycles, cudaStream_t stream, cudaEvent_t done) {
    k_spin<<<1, 1, 0, stream>>>(cycles);
    return cudaEventRecord(done, stream) == cudaSuccess && cudaEventSynchronize(done) == cudaSuccess;
}

extern "C" {

// Call repeatedly from one thread while recording. `first` starts a new recording.
// Returns 1 after holding the GPU busy for ~3 ms, 0 if something else already keeps it fast, < 0 on error.
int bw_cohere_keep_awake(int first) {
    static cudaStream_t stream = nullptr;
    static cudaEvent_t done = nullptr;
    static double full_khz = 0.0;
    static bool holding = false;
    if (first) holding = false;
    if (!stream) {
        int dev = 0;
        int khz = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev) != cudaSuccess) return -1;
        full_khz = (double)khz;
        if (cudaStreamCreate(&stream) != cudaSuccess) { stream = nullptr; return -1; }
        // Blocking sync sleeps instead of burning a CPU core while we wait.
        if (cudaEventCreateWithFlags(&done, cudaEventBlockingSync | cudaEventDisableTiming) != cudaSuccess) {
            cudaStreamDestroy(stream);
            stream = nullptr;
            return -1;
        }
    }
    if (!holding) {
        // A fixed number of cycles takes longer on a slow clock, so timing it reveals the clock.
        // (NVML could report it directly, but loading NVML costs 25 MB of RAM.)
        const long long PROBE = 1000000LL;
        double best_ms = 1e9;
        for (int i = 0; i < 2; i++) {
            auto t0 = std::chrono::steady_clock::now();
            if (!spin_and_wait(PROBE, stream, done)) return -1;
            best_ms = std::min(best_ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        if ((double)PROBE / best_ms >= 0.7 * full_khz) return 0;
        holding = true;
    }
    if (!spin_and_wait(5000000LL, stream, done)) return -1;
    return 1;
}

void *bw_cohere_load_ex(const char *safetensors_path, int use_int8) {
    // Verify a CUDA sm_80+ device is available before allocating anything
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        fprintf(stderr, "[cohere_cuda] no CUDA-capable NVIDIA GPU found\n");
        return nullptr;
    }
    int chosen_dev = -1;
    for (int d = 0; d < dev_count; d++) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) == cudaSuccess && prop.major >= 8) {
            chosen_dev = d;
            break;
        }
    }
    if (chosen_dev < 0) {
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, 0);
        fprintf(stderr, "[cohere_cuda] GPU '%s' (sm_%d%d) is unsupported: Cohere CUDA engine requires Ampere or newer (sm_80+) for BF16 Tensor Cores\n",
                prop.name, prop.major, prop.minor);
        return nullptr;
    }
    if (cudaSetDevice(chosen_dev) != cudaSuccess) {
        fprintf(stderr, "[cohere_cuda] cudaSetDevice(%d) failed\n", chosen_dev);
        return nullptr;
    }

    FILE *fp = fopen(safetensors_path, "rb");
    if (!fp) {
        fprintf(stderr, "[cohere_cuda] failed to open %s\n", safetensors_path);
        return nullptr;
    }
    uint64_t hdr_len = 0;
    if (fread(&hdr_len, 8, 1, fp) != 1 || hdr_len > 64 * 1024 * 1024) {
        fclose(fp);
        return nullptr;
    }
    std::string hdr(hdr_len, '\0');
    if (fread(hdr.data(), 1, hdr_len, fp) != hdr_len) {
        fclose(fp);
        return nullptr;
    }
    uint64_t data_base = 8 + hdr_len;

    std::unordered_map<std::string, TensorMeta> metas;
    if (!parse_safetensors_header(hdr, metas)) {
        fprintf(stderr, "[cohere_cuda] failed to parse safetensors header\n");
        fclose(fp);
        return nullptr;
    }

    auto *eng = new CohereEngine();
    eng->use_int8 = use_int8 ? 1 : 0;

    // Auto-detect architecture dimensions from safetensors (supports Nano AND Full Cohere 2.0!)
    while (metas.count("encoder.layers." + std::to_string(eng->enc_layers) + ".norm_conv.weight")) {
        eng->enc_layers++;
    }
    while (metas.count("transf_decoder._decoder.layers." + std::to_string(eng->dec_layers) + ".self_norm.weight")) {
        eng->dec_layers++;
    }
    if (eng->enc_layers == 0 || eng->dec_layers == 0) {
        fprintf(stderr, "[cohere_cuda] invalid model: enc=%d dec=%d\n", eng->enc_layers, eng->dec_layers);
        delete eng;
        fclose(fp);
        return nullptr;
    }

    auto req_dim = [&](const std::string &name, size_t axis, int &out_val) -> bool {
        auto it = metas.find(name);
        if (it == metas.end() || it->second.shape.size() <= axis || it->second.shape[axis] <= 0) {
            fprintf(stderr, "[cohere_cuda] invalid/missing tensor shape for %s\n", name.c_str());
            return false;
        }
        out_val = (int)it->second.shape[axis];
        return true;
    };

    int k_proj_dim = 0;
    if (!req_dim("encoder.final_norm.weight", 0, eng->enc_dim) ||
        !req_dim("encoder.layers.0.feed_forward1.gate_proj.weight", 0, eng->enc_ff) ||
        !req_dim("encoder.layers.0.self_attn.q_norm.weight", 0, eng->enc_head_dim) ||
        !req_dim("encoder.layers.0.conv.depthwise_conv.weight", 2, eng->conv_kernel) ||
        !req_dim("encoder.pre_encode.conv.0.weight", 0, eng->sub_ch) ||
        !req_dim("transf_decoder._decoder.final_norm.weight", 0, eng->dec_dim) ||
        !req_dim("transf_decoder._decoder.layers.0.ffn.gate_proj.weight", 0, eng->dec_ff) ||
        !req_dim("transf_decoder._decoder.layers.0.self_attention.q_norm.weight", 0, eng->dec_head_dim) ||
        !req_dim("transf_decoder._decoder.layers.0.self_attention.k_proj.weight", 0, k_proj_dim) ||
        !req_dim("transf_decoder._decoder.embedding.token_embedding.weight", 0, eng->vocab_size)) {
        delete eng;
        fclose(fp);
        return nullptr;
    }
    if (eng->enc_head_dim <= 0 || eng->enc_head_dim > 256 || (eng->enc_dim % eng->enc_head_dim) != 0 ||
        eng->dec_head_dim <= 0 || eng->dec_head_dim > 256 || (eng->dec_dim % eng->dec_head_dim) != 0 ||
        (k_proj_dim % eng->dec_head_dim) != 0) {
        fprintf(stderr, "[cohere_cuda] unsupported head dimensions: enc=%d/%d dec=%d/%d\n",
                eng->enc_dim, eng->enc_head_dim, eng->dec_dim, eng->dec_head_dim);
        delete eng;
        fclose(fp);
        return nullptr;
    }
    eng->enc_heads = eng->enc_dim / eng->enc_head_dim;
    eng->dec_heads = eng->dec_dim / eng->dec_head_dim;
    eng->dec_kv_heads = k_proj_dim / eng->dec_head_dim;

    // Load host mel filterbank & Hann window from safetensors
    auto read_bf16_to_host_f32 = [&](const std::string &name, std::vector<float> &out) -> bool {
        auto it = metas.find(name);
        if (it == metas.end()) return false;
        if (it->second.dtype != "BF16") {
            fprintf(stderr, "[cohere_cuda] expected BF16 dtype for %s, got %s\n", name.c_str(), it->second.dtype.c_str());
            return false;
        }
        size_t bytes = (size_t)(it->second.off_end - it->second.off_start);
        std::vector<uint16_t> raw(bytes / 2);
        fseeko(fp, (off_t)(data_base + it->second.off_start), SEEK_SET);
        if (fread(raw.data(), 1, bytes, fp) != bytes) return false;
        out.resize(raw.size());
        for (size_t i = 0; i < raw.size(); i++) out[i] = host_bf16_to_f32(raw[i]);
        return true;
    };
    if (!read_bf16_to_host_f32("preprocessor.featurizer.fb", eng->mel_fb) ||
        !read_bf16_to_host_f32("preprocessor.featurizer.window", eng->hann_win) ||
        eng->mel_fb.size() != (size_t)(128 * 257) || eng->hann_win.size() != 400u) {
        fprintf(stderr, "[cohere_cuda] missing or incompatible preprocessor.featurizer tensors (fb=%zu, win=%zu)\n",
                eng->mel_fb.size(), eng->hann_win.size());
        delete eng;
        fclose(fp);
        return nullptr;
    }

    // Collect required GPU tensors (BF16 raw or on-the-fly W8A16 per-row INT8) into one contiguous slab!
    struct Bf16Item {
        std::string name;
        bf16 **dst_ptr;
        size_t slab_offset;
        size_t bytes;
    };
    struct LinItem {
        std::string name;
        LinW *dst;
        int rows;
        int cols;
        size_t w_offset;
        size_t s_offset;
        size_t src_bytes;
    };
    std::vector<Bf16Item> bf16_items;
    std::vector<LinItem> lin_items;
    size_t total_bytes = 0;

    auto align256 = [&]() { total_bytes = (total_bytes + 255) & ~(size_t)255; };

    auto reg = [&](const std::string &name, bf16 **ptr) -> bool {
        auto it = metas.find(name);
        if (it == metas.end()) {
            fprintf(stderr, "[cohere_cuda] missing tensor: %s\n", name.c_str());
            return false;
        }
        if (it->second.dtype != "BF16") {
            fprintf(stderr, "[cohere_cuda] expected BF16 for %s, got %s\n", name.c_str(), it->second.dtype.c_str());
            return false;
        }
        size_t bytes = (size_t)(it->second.off_end - it->second.off_start);
        align256();
        bf16_items.push_back({name, ptr, total_bytes, bytes});
        total_bytes += bytes;
        return true;
    };

    auto reg_lin = [&](const std::string &name, LinW *dst) -> bool {
        auto it = metas.find(name);
        if (it == metas.end()) {
            fprintf(stderr, "[cohere_cuda] missing linear tensor: %s\n", name.c_str());
            return false;
        }
        if (it->second.dtype != "BF16") {
            fprintf(stderr, "[cohere_cuda] expected BF16 for %s, got %s\n", name.c_str(), it->second.dtype.c_str());
            return false;
        }
        size_t src_bytes = (size_t)(it->second.off_end - it->second.off_start);
        size_t elems = src_bytes / 2;
        int rows = (!it->second.shape.empty()) ? (int)it->second.shape[0] : 1;
        int cols = (rows > 0) ? (int)(elems / (size_t)rows) : 1;
        align256();
        size_t w_off = total_bytes;
        if (eng->use_int8) {
            total_bytes += elems; // 1 byte per weight (INT8)
            align256();
            size_t s_off = total_bytes;
            total_bytes += (size_t)rows * sizeof(float);
            lin_items.push_back({name, dst, rows, cols, w_off, s_off, src_bytes});
        } else {
            total_bytes += src_bytes; // 2 bytes per weight (BF16)
            lin_items.push_back({name, dst, rows, cols, w_off, 0, src_bytes});
        }
        return true;
    };

    bool ok = true;
    ok &= reg("encoder.pre_encode.conv.0.weight", &eng->conv0_w);
    ok &= reg("encoder.pre_encode.conv.0.bias", &eng->conv0_b);
    ok &= reg("encoder.pre_encode.conv.2.weight", &eng->conv2_w);
    ok &= reg("encoder.pre_encode.conv.2.bias", &eng->conv2_b);
    ok &= reg("encoder.pre_encode.conv.3.weight", &eng->conv3_w);
    ok &= reg("encoder.pre_encode.conv.3.bias", &eng->conv3_b);
    ok &= reg("encoder.pre_encode.conv.5.weight", &eng->conv5_w);
    ok &= reg("encoder.pre_encode.conv.5.bias", &eng->conv5_b);
    ok &= reg("encoder.pre_encode.conv.6.weight", &eng->conv6_w);
    ok &= reg("encoder.pre_encode.conv.6.bias", &eng->conv6_b);
    ok &= reg_lin("encoder.pre_encode.out.weight", &eng->pre_out_w);
    ok &= reg("encoder.pre_encode.out.bias", &eng->pre_out_b);
    ok &= reg("encoder.final_norm.weight", &eng->enc_final_norm);
    ok &= reg_lin("transf_decoder._decoder.encoder_bridge.weight", &eng->enc_bridge_w);
    ok &= reg("transf_decoder._decoder.embedding.token_embedding.weight", &eng->tok_emb);
    ok &= reg("transf_decoder._decoder.final_norm.weight", &eng->dec_final_norm);

    eng->enc.resize(eng->enc_layers);
    for (int l = 0; l < eng->enc_layers; l++) {
        std::string p = "encoder.layers." + std::to_string(l) + ".";
        auto &w = eng->enc[l];
        ok &= reg(p + "norm_feed_forward1.weight", &w.norm_ff1);
        ok &= reg_lin(p + "feed_forward1.gate_proj.weight", &w.ff1_gate_w);
        ok &= reg(p + "feed_forward1.gate_proj.bias", &w.ff1_gate_b);
        ok &= reg_lin(p + "feed_forward1.up_proj.weight", &w.ff1_up_w);
        ok &= reg(p + "feed_forward1.up_proj.bias", &w.ff1_up_b);
        ok &= reg_lin(p + "feed_forward1.down_proj.weight", &w.ff1_down_w);
        ok &= reg(p + "feed_forward1.down_proj.bias", &w.ff1_down_b);
        ok &= reg(p + "norm_self_att.weight", &w.norm_att);
        ok &= reg_lin(p + "self_attn.linear_q.weight", &w.q_w);
        ok &= reg_lin(p + "self_attn.linear_k.weight", &w.k_w);
        ok &= reg_lin(p + "self_attn.linear_v.weight", &w.v_w);
        ok &= reg_lin(p + "self_attn.linear_out.weight", &w.o_w);
        ok &= reg(p + "self_attn.linear_out.bias", &w.o_b);
        ok &= reg(p + "self_attn.q_norm.weight", &w.q_norm);
        ok &= reg(p + "self_attn.k_norm.weight", &w.k_norm);
        ok &= reg(p + "norm_conv.weight", &w.norm_conv);
        ok &= reg_lin(p + "conv.pointwise_conv1.weight", &w.pw1_w);
        ok &= reg(p + "conv.pointwise_conv1.bias", &w.pw1_b);
        ok &= reg(p + "conv.depthwise_conv.weight", &w.dw_w);
        ok &= reg(p + "conv.depthwise_conv.bias", &w.dw_b);
        ok &= reg_lin(p + "conv.pointwise_conv2.weight", &w.pw2_w);
        ok &= reg(p + "conv.pointwise_conv2.bias", &w.pw2_b);
        ok &= reg(p + "norm_feed_forward2.weight", &w.norm_ff2);
        ok &= reg_lin(p + "feed_forward2.gate_proj.weight", &w.ff2_gate_w);
        ok &= reg(p + "feed_forward2.gate_proj.bias", &w.ff2_gate_b);
        ok &= reg_lin(p + "feed_forward2.up_proj.weight", &w.ff2_up_w);
        ok &= reg(p + "feed_forward2.up_proj.bias", &w.ff2_up_b);
        ok &= reg_lin(p + "feed_forward2.down_proj.weight", &w.ff2_down_w);
        ok &= reg(p + "feed_forward2.down_proj.bias", &w.ff2_down_b);
    }

    eng->dec.resize(eng->dec_layers);
    for (int l = 0; l < eng->dec_layers; l++) {
        std::string p = "transf_decoder._decoder.layers." + std::to_string(l) + ".";
        auto &w = eng->dec[l];
        ok &= reg(p + "self_norm.weight", &w.self_norm);
        ok &= reg_lin(p + "self_attention.q_proj.weight", &w.sq_w);
        ok &= reg_lin(p + "self_attention.k_proj.weight", &w.sk_w);
        ok &= reg_lin(p + "self_attention.v_proj.weight", &w.sv_w);
        ok &= reg_lin(p + "self_attention.o_proj.weight", &w.so_w);
        ok &= reg(p + "self_attention.q_norm.weight", &w.sq_norm);
        ok &= reg(p + "self_attention.k_norm.weight", &w.sk_norm);
        ok &= reg(p + "cross_norm.weight", &w.cross_norm);
        ok &= reg_lin(p + "cross_attention.q_proj.weight", &w.cq_w);
        ok &= reg_lin(p + "cross_attention.k_proj.weight", &w.ck_w);
        ok &= reg_lin(p + "cross_attention.v_proj.weight", &w.cv_w);
        ok &= reg_lin(p + "cross_attention.o_proj.weight", &w.co_w);
        ok &= reg(p + "cross_attention.q_norm.weight", &w.cq_norm);
        ok &= reg(p + "cross_attention.k_norm.weight", &w.ck_norm);
        ok &= reg(p + "ffn_norm.weight", &w.ffn_norm);
        ok &= reg_lin(p + "ffn.gate_proj.weight", &w.fg_w);
        ok &= reg_lin(p + "ffn.up_proj.weight", &w.fu_w);
        ok &= reg_lin(p + "ffn.down_proj.weight", &w.fd_w);
    }

    if (!ok) {
        delete eng;
        fclose(fp);
        return nullptr;
    }

    // Allocate single GPU slab and stream tensors in small chunks -> ZERO retained CPU copy!
    if (cudaMalloc(&eng->gpu_slab, total_bytes) != cudaSuccess) {
        fprintf(stderr, "[cohere_cuda] cudaMalloc(%zu) failed\n", total_bytes);
        delete eng;
        fclose(fp);
        return nullptr;
    }
    eng->gpu_slab_bytes = total_bytes;

    const size_t CHUNK = 4 * 1024 * 1024; // 4 MB reusable staging buffer
    std::vector<uint8_t> stage(CHUNK);
    for (auto &it : bf16_items) {
        *it.dst_ptr = (bf16 *)((uint8_t *)eng->gpu_slab + it.slab_offset);
        const auto &m = metas[it.name];
        fseeko(fp, (off_t)(data_base + m.off_start), SEEK_SET);
        size_t rem = it.bytes;
        size_t dst_off = 0;
        while (rem > 0) {
            size_t nread = std::min(rem, CHUNK);
            if (fread(stage.data(), 1, nread, fp) != nread) {
                cudaFree(eng->gpu_slab);
                delete eng;
                fclose(fp);
                return nullptr;
            }
            cudaMemcpy((uint8_t *)(*it.dst_ptr) + dst_off, stage.data(), nread, cudaMemcpyHostToDevice);
            rem -= nread;
            dst_off += nread;
        }
    }

    std::vector<int8_t> q_stage;
    std::vector<float> s_stage;
    for (auto &it : lin_items) {
        const auto &m = metas[it.name];
        fseeko(fp, (off_t)(data_base + m.off_start), SEEK_SET);
        if (!eng->use_int8) {
            bf16 *dst_w = (bf16 *)((uint8_t *)eng->gpu_slab + it.w_offset);
            it.dst->w_bf16 = dst_w;
            it.dst->w_i8 = nullptr;
            it.dst->scale = nullptr;
            size_t rem = it.src_bytes;
            size_t dst_off = 0;
            while (rem > 0) {
                size_t nread = std::min(rem, CHUNK);
                if (fread(stage.data(), 1, nread, fp) != nread) {
                    cudaFree(eng->gpu_slab);
                    delete eng;
                    fclose(fp);
                    return nullptr;
                }
                cudaMemcpy((uint8_t *)dst_w + dst_off, stage.data(), nread, cudaMemcpyHostToDevice);
                rem -= nread;
                dst_off += nread;
            }
        } else {
            int8_t *dst_q = (int8_t *)((uint8_t *)eng->gpu_slab + it.w_offset);
            float *dst_s = (float *)((uint8_t *)eng->gpu_slab + it.s_offset);
            it.dst->w_bf16 = nullptr;
            it.dst->w_i8 = dst_q;
            it.dst->scale = dst_s;
            s_stage.resize(it.rows);
            size_t row_bf16_bytes = (size_t)it.cols * 2;
            int rows_per_chunk = std::max(1, (int)(CHUNK / row_bf16_bytes));
            q_stage.resize((size_t)rows_per_chunk * it.cols);
            int r0 = 0;
            while (r0 < it.rows) {
                int rc = std::min(rows_per_chunk, it.rows - r0);
                size_t nread = (size_t)rc * row_bf16_bytes;
                if (fread(stage.data(), 1, nread, fp) != nread) {
                    cudaFree(eng->gpu_slab);
                    delete eng;
                    fclose(fp);
                    return nullptr;
                }
                const uint16_t *src_u16 = (const uint16_t *)stage.data();
                for (int r = 0; r < rc; r++) {
                    const uint16_t *row_in = src_u16 + (size_t)r * it.cols;
                    int8_t *row_out = q_stage.data() + (size_t)r * it.cols;
                    float amax = 0.0f;
                    for (int c = 0; c < it.cols; c++) {
                        float v = fabsf(host_bf16_to_f32(row_in[c]));
                        if (v > amax) amax = v;
                    }
                    float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                    float inv_sc = 1.0f / sc;
                    s_stage[r0 + r] = sc;
                    for (int c = 0; c < it.cols; c++) {
                        float v = host_bf16_to_f32(row_in[c]) * inv_sc;
                        int iv = (int)lrintf(v);
                        if (iv > 127) iv = 127;
                        if (iv < -127) iv = -127;
                        row_out[c] = (int8_t)iv;
                    }
                }
                cudaMemcpy(dst_q + (size_t)r0 * it.cols, q_stage.data(), (size_t)rc * it.cols, cudaMemcpyHostToDevice);
                r0 += rc;
            }
            cudaMemcpy(dst_s, s_stage.data(), (size_t)it.rows * sizeof(float), cudaMemcpyHostToDevice);
        }
    }

    // Pre-fold BatchNorm1d parameters (scale = w / sqrt(var + 1e-5), shift = b - mean * scale)
    size_t bn_elems = (size_t)eng->enc_layers * eng->enc_dim * 2;
    std::vector<float> bn_host(bn_elems);
    for (int l = 0; l < eng->enc_layers; l++) {
        std::string p = "encoder.layers." + std::to_string(l) + ".conv.batch_norm.";
        std::vector<float> bw, bb, bm, bv;
        if (!read_bf16_to_host_f32(p + "weight", bw) ||
            !read_bf16_to_host_f32(p + "bias", bb) ||
            !read_bf16_to_host_f32(p + "running_mean", bm) ||
            !read_bf16_to_host_f32(p + "running_var", bv) ||
            (int)bw.size() < eng->enc_dim || (int)bb.size() < eng->enc_dim ||
            (int)bm.size() < eng->enc_dim || (int)bv.size() < eng->enc_dim) {
            fprintf(stderr, "[cohere_cuda] failed to read batch_norm tensors for layer %d\n", l);
            cudaFree(eng->gpu_slab);
            delete eng;
            fclose(fp);
            return nullptr;
        }
        float *sc = bn_host.data() + (size_t)l * eng->enc_dim * 2;
        float *sh = sc + eng->enc_dim;
        for (int c = 0; c < eng->enc_dim; c++) {
            float s = bw[c] / sqrtf(bv[c] + 1e-5f);
            sc[c] = s;
            sh[c] = bb[c] - bm[c] * s;
        }
    }
    if (cudaMalloc(&eng->gpu_bn_buf, bn_elems * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(eng->gpu_bn_buf, bn_host.data(), bn_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        fprintf(stderr, "[cohere_cuda] failed to allocate/upload batch_norm buffer\n");
        if (eng->gpu_bn_buf) cudaFree(eng->gpu_bn_buf);
        cudaFree(eng->gpu_slab);
        delete eng;
        fclose(fp);
        return nullptr;
    }
    for (int l = 0; l < eng->enc_layers; l++) {
        eng->enc[l].bn_scale = eng->gpu_bn_buf + (size_t)l * eng->enc_dim * 2;
        eng->enc[l].bn_shift = eng->enc[l].bn_scale + eng->enc_dim;
    }

    fclose(fp);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        fprintf(stderr, "[cohere_cuda] CUDA synchronize failed after model load\n");
        cudaFree(eng->gpu_bn_buf);
        cudaFree(eng->gpu_slab);
        delete eng;
        return nullptr;
    }

    // Release temporary staging & safetensors header arenas back to OS immediately
    stage.clear(); stage.shrink_to_fit();
    q_stage.clear(); q_stage.shrink_to_fit();
    s_stage.clear(); s_stage.shrink_to_fit();
    metas.clear();
    hdr.clear(); hdr.shrink_to_fit();
#ifdef __GLIBC__
    malloc_trim(0);
#endif

    return (void *)eng;
}

void *bw_cohere_load(const char *safetensors_path) {
    return bw_cohere_load_ex(safetensors_path, 1);
}

void bw_cohere_free(void *handle) {
    if (!handle) return;
    auto *eng = (CohereEngine *)handle;
    if (eng->scratch_ptr) cudaFree(eng->scratch_ptr);
    if (eng->gpu_slab) cudaFree(eng->gpu_slab);
    if (eng->gpu_bn_buf) cudaFree(eng->gpu_bn_buf);
    delete eng;
}

// Runs Cohere Transcribe 2.0 inference on 16 kHz mono float32 PCM (`num_samples` <= 35*16000).
// Writes generated token IDs (excluding prompt & EOS) into `out_tokens` (capacity `max_out`).
// Returns number of generated tokens, or < 0 on error.
int bw_cohere_transcribe_chunk(
    void *handle,
    const float *pcm, int num_samples,
    const int32_t *prompt_ids, int prompt_len,
    int32_t eos_id, int max_new_tokens,
    int32_t *out_tokens, int max_out
) {
    if (!handle || !pcm || num_samples <= 0 || !prompt_ids || prompt_len <= 0) return -1;
    if (num_samples < 320) return 0; // < 20ms too short for 3x strided-2 subsampling
    auto *eng = (CohereEngine *)handle;

    // 1. Extract log-Mel features on CPU
    std::vector<bf16> mel_host;
    int T_mel = 0, T_valid = 0;
    extract_mel_features(eng, pcm, num_samples, mel_host, T_mel, T_valid);

    // Subsampling output dimensions (3 strided-2 k=3 p=1 layers)
    auto sub_len = [](int L) { return (L + 2 - 3) / 2 + 1; };
    int T1 = sub_len(T_mel), F1 = 64, V1 = sub_len(T_valid);
    int T2 = sub_len(T1),    F2 = 32, V2 = sub_len(V1);
    int T3 = sub_len(T2),    F3 = 16, V3 = sub_len(V2);
    int T_enc = T3;
    if (T1 <= 0 || T2 <= 0 || T_enc <= 0) return 0;
    int C = eng->sub_ch;
    int D = eng->enc_dim;
    int FF = eng->enc_ff;
    int H = eng->enc_heads;
    int Dh = eng->enc_head_dim;

    // Single reusable GPU scratch bump-slab -> ZERO per-call cudaMalloc/cudaFree overhead!
    int max_dec_len = std::min(512, prompt_len + max_new_tokens);
    int DD = eng->dec_dim;
    int DFF = eng->dec_ff;
    int DH = eng->dec_heads;
    int DKV = eng->dec_kv_heads;
    int DDh = eng->dec_head_dim;
    size_t enc_max_buf = (size_t)T_enc * std::max(FF, 2 * D);

    auto align256 = [](size_t x) { return (x + 255) & ~(size_t)255; };
    size_t need = 0;
    auto reserve = [&](size_t bytes) -> size_t {
        need = align256(need);
        size_t off = need;
        need += bytes;
        return off;
    };

    size_t off_mel      = reserve((size_t)T_mel * 128 * sizeof(bf16));
    size_t off_s1       = reserve((size_t)C * T1 * F1 * sizeof(bf16));
    size_t off_s2       = reserve((size_t)C * T2 * F2 * sizeof(bf16));
    size_t off_s3       = reserve((size_t)C * T2 * F2 * sizeof(bf16));
    size_t off_flat     = reserve((size_t)T_enc * (C * F3) * sizeof(bf16));
    size_t off_x        = reserve((size_t)T_enc * D * sizeof(bf16));
    size_t off_norm     = reserve((size_t)T_enc * D * sizeof(bf16));
    size_t off_a        = reserve(enc_max_buf * sizeof(bf16));
    size_t off_b        = reserve(enc_max_buf * sizeof(bf16));
    size_t off_c        = reserve(enc_max_buf * sizeof(bf16));
    size_t off_d        = reserve((size_t)T_enc * D * sizeof(bf16));
    size_t off_q        = reserve((size_t)H * T_enc * Dh * sizeof(bf16));
    size_t off_k        = reserve((size_t)H * T_enc * Dh * sizeof(bf16));
    size_t off_v        = reserve((size_t)H * T_enc * Dh * sizeof(bf16));
    size_t off_enc_dec  = reserve((size_t)T_enc * DD * sizeof(bf16));
    size_t off_ctmp     = reserve((size_t)T_enc * DD * sizeof(bf16));
    size_t off_ck       = reserve((size_t)eng->dec_layers * DH * T_enc * DDh * sizeof(bf16));
    size_t off_cv       = reserve((size_t)eng->dec_layers * DH * T_enc * DDh * sizeof(bf16));
    size_t off_sk_cache = reserve((size_t)eng->dec_layers * DKV * max_dec_len * DDh * sizeof(bf16));
    size_t off_sv_cache = reserve((size_t)eng->dec_layers * DKV * max_dec_len * DDh * sizeof(bf16));
    size_t off_dx       = reserve((size_t)DD * sizeof(bf16));
    size_t off_dn       = reserve((size_t)DD * sizeof(bf16));
    size_t off_da       = reserve((size_t)DFF * sizeof(bf16));
    size_t off_db       = reserve((size_t)DFF * sizeof(bf16));
    size_t off_dc       = reserve((size_t)DD * sizeof(bf16));
    size_t off_logits   = reserve((size_t)eng->vocab_size * sizeof(bf16));
    size_t off_argmax   = reserve(sizeof(int));

    if (need > eng->scratch_bytes) {
        if (eng->scratch_ptr) { cudaFree(eng->scratch_ptr); eng->scratch_ptr = nullptr; eng->scratch_bytes = 0; }
        size_t alloc_sz = std::max(need, (size_t)(24 * 1024 * 1024));
        if (cudaMalloc(&eng->scratch_ptr, alloc_sz) != cudaSuccess) return -2;
        eng->scratch_bytes = alloc_sz;
    }

    uint8_t *sb = (uint8_t *)eng->scratch_ptr;
    bf16 *d_mel      = (bf16 *)(sb + off_mel);
    bf16 *d_s1       = (bf16 *)(sb + off_s1);
    bf16 *d_s2       = (bf16 *)(sb + off_s2);
    bf16 *d_s3       = (bf16 *)(sb + off_s3);
    bf16 *d_flat     = (bf16 *)(sb + off_flat);
    bf16 *d_x        = (bf16 *)(sb + off_x);
    bf16 *d_norm     = (bf16 *)(sb + off_norm);
    bf16 *d_a        = (bf16 *)(sb + off_a);
    bf16 *d_b        = (bf16 *)(sb + off_b);
    bf16 *d_c        = (bf16 *)(sb + off_c);
    bf16 *d_d        = (bf16 *)(sb + off_d);
    bf16 *d_q        = (bf16 *)(sb + off_q);
    bf16 *d_k        = (bf16 *)(sb + off_k);
    bf16 *d_v        = (bf16 *)(sb + off_v);
    bf16 *d_enc_dec  = (bf16 *)(sb + off_enc_dec);
    bf16 *d_ctmp     = (bf16 *)(sb + off_ctmp);
    bf16 *d_ck       = (bf16 *)(sb + off_ck);
    bf16 *d_cv       = (bf16 *)(sb + off_cv);
    bf16 *d_sk_cache = (bf16 *)(sb + off_sk_cache);
    bf16 *d_sv_cache = (bf16 *)(sb + off_sv_cache);
    bf16 *d_dx       = (bf16 *)(sb + off_dx);
    bf16 *d_dn       = (bf16 *)(sb + off_dn);
    bf16 *d_da       = (bf16 *)(sb + off_da);
    bf16 *d_db       = (bf16 *)(sb + off_db);
    bf16 *d_dc       = (bf16 *)(sb + off_dc);
    bf16 *d_logits   = (bf16 *)(sb + off_logits);
    int  *d_argmax   = (int  *)(sb + off_argmax);

    auto cleanup = [&]() {
        // Trim oversized scratch slab (>48 MB, e.g. after a 35s clip) so idle VRAM stays tight
        if (eng->scratch_bytes > (size_t)(48 * 1024 * 1024)) {
            cudaFree(eng->scratch_ptr);
            eng->scratch_ptr = nullptr;
            eng->scratch_bytes = 0;
        }
    };

    if (cudaMemcpy(d_mel, mel_host.data(), mel_host.size() * sizeof(bf16), cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        return -2;
    }

    auto next_pow2_min64 = [](int v) {
        int p = 64;
        while (p < v && p < 256) p <<= 1;
        return p;
    };
    const int BLK = 256;
    auto grid = [&](int n) { return (n + BLK - 1) / BLK; };

    // 2. Encoder Subsampler
    k_conv2d_in1_silu<<<grid(C * T1 * F1), BLK>>>(d_mel, eng->conv0_w, eng->conv0_b, d_s1, T_mel, 128, C, T1, F1, V1);
    k_dwconv2d_s2<<<grid(C * T2 * F2), BLK>>>(d_s1, eng->conv2_w, eng->conv2_b, d_s2, C, T1, F1, T2, F2, V2);
    // Pointwise conv3: [C, C] @ [C, T2*F2] -> [C, T2*F2]
    if (gemm_nn(eng->conv3_w, d_s2, d_s3, C, T2 * F2, C) != 0) { cleanup(); return -3; }
    k_pw_bias_silu_mask<<<grid(C * T2 * F2), BLK>>>(d_s3, eng->conv3_b, C, T2, F2, V2);

    k_dwconv2d_s2<<<grid(C * T3 * F3), BLK>>>(d_s3, eng->conv5_w, eng->conv5_b, d_s2, C, T2, F2, T3, F3, V3);
    if (gemm_nn(eng->conv6_w, d_s2, d_s3, C, T3 * F3, C) != 0) { cleanup(); return -3; }
    k_pw_bias_silu_mask<<<grid(C * T3 * F3), BLK>>>(d_s3, eng->conv6_b, C, T3, F3, V3);

    k_ctf_to_tcf<<<grid(C * T3 * F3), BLK>>>(d_s3, d_flat, C, T3, F3);
    if (gemm_nt(d_flat, eng->pre_out_w, d_x, T_enc, D, C * F3) != 0) { cleanup(); return -3; }
    k_add_bias<<<grid(T_enc * D), BLK>>>(d_x, eng->pre_out_b, T_enc, D);

    // 3. FastConformer Encoder Layers (supports Nano Dh=96 AND Full 2.0 Dh=160!)
    int T_eff = (V3 > 0 && V3 <= T_enc) ? V3 : T_enc;
    int enc_attn_blk = next_pow2_min64(Dh);
    size_t enc_attn_smem = (enc_attn_blk + 2 * Dh) * sizeof(float);
    size_t enc_qk_smem = (size_t)enc_attn_blk * sizeof(float);

    for (int l = 0; l < eng->enc_layers; l++) {
        const auto &w = eng->enc[l];

        // 3a. Half-step FFN 1
        k_rmsnorm<<<T_eff, 256, 256 * sizeof(float)>>>(d_x, w.norm_ff1, d_norm, T_eff, D, eng->rms_eps);
        gemm_nt(d_norm, w.ff1_gate_w, d_a, T_eff, FF, D);
        gemm_nt(d_norm, w.ff1_up_w, d_b, T_eff, FF, D);
        k_swiglu<<<grid(T_eff * FF), BLK>>>(d_a, w.ff1_gate_b, d_b, w.ff1_up_b, d_c, T_eff, FF);
        gemm_nt(d_c, w.ff1_down_w, d_d, T_eff, D, FF);
        k_add_bias<<<grid(T_eff * D), BLK>>>(d_d, w.ff1_down_b, T_eff, D);
        k_residual_add<<<grid(T_eff * D), BLK>>>(d_x, d_d, 0.5f, T_eff * D);

        // 3b. Bidirectional Self-Attention with QK-RMSNorm + RoPE
        k_rmsnorm<<<T_eff, 256, 256 * sizeof(float)>>>(d_x, w.norm_att, d_norm, T_eff, D, eng->rms_eps);
        gemm_nt(d_norm, w.q_w, d_a, T_eff, D, D);
        gemm_nt(d_norm, w.k_w, d_b, T_eff, D, D);
        gemm_nt(d_norm, w.v_w, d_c, T_eff, D, D);
        k_qk_norm_rope<<<T_eff * H, enc_attn_blk, enc_qk_smem>>>(d_a, w.q_norm, d_q, T_eff, H, Dh, 0, eng->rope_theta, eng->rms_eps, true);
        k_qk_norm_rope<<<T_eff * H, enc_attn_blk, enc_qk_smem>>>(d_b, w.k_norm, d_k, T_eff, H, Dh, 0, eng->rope_theta, eng->rms_eps, true);
        k_thd_to_htd<<<grid(T_eff * D), BLK>>>(d_c, d_v, T_eff, H, Dh);
        k_attention<<<H * T_eff, enc_attn_blk, enc_attn_smem>>>(
            d_q, d_k, d_v, d_a, H, H, T_eff, T_eff, Dh, 1.0f / sqrtf((float)Dh), false, 0);
        gemm_nt(d_a, w.o_w, d_d, T_eff, D, D);
        k_add_bias<<<grid(T_eff * D), BLK>>>(d_d, w.o_b, T_eff, D);
        k_residual_add<<<grid(T_eff * D), BLK>>>(d_x, d_d, 1.0f, T_eff * D);

        // 3c. Conformer Convolution Module
        k_rmsnorm<<<T_eff, 256, 256 * sizeof(float)>>>(d_x, w.norm_conv, d_norm, T_eff, D, eng->rms_eps);
        gemm_nt(d_norm, w.pw1_w, d_a, T_eff, 2 * D, D);
        k_glu_to_ct<<<grid(T_eff * D), BLK>>>(d_a, w.pw1_b, d_b, T_eff, D);
        k_dwconv1d_bn_silu_to_tc<<<grid(T_eff * D), BLK>>>(
            d_b, w.dw_w, w.dw_b, w.bn_scale, w.bn_shift, d_c, T_eff, D, eng->conv_kernel);
        gemm_nt(d_c, w.pw2_w, d_d, T_eff, D, D);
        k_add_bias<<<grid(T_eff * D), BLK>>>(d_d, w.pw2_b, T_eff, D);
        k_residual_add<<<grid(T_eff * D), BLK>>>(d_x, d_d, 1.0f, T_eff * D);

        // 3d. Half-step FFN 2
        k_rmsnorm<<<T_eff, 256, 256 * sizeof(float)>>>(d_x, w.norm_ff2, d_norm, T_eff, D, eng->rms_eps);
        gemm_nt(d_norm, w.ff2_gate_w, d_a, T_eff, FF, D);
        gemm_nt(d_norm, w.ff2_up_w, d_b, T_eff, FF, D);
        k_swiglu<<<grid(T_eff * FF), BLK>>>(d_a, w.ff2_gate_b, d_b, w.ff2_up_b, d_c, T_eff, FF);
        gemm_nt(d_c, w.ff2_down_w, d_d, T_eff, D, FF);
        k_add_bias<<<grid(T_eff * D), BLK>>>(d_d, w.ff2_down_b, T_eff, D);
        k_residual_add<<<grid(T_eff * D), BLK>>>(d_x, d_d, 0.5f, T_eff * D);
    }

    // Final encoder norm + bridge to decoder width (768 -> 1024)
    k_rmsnorm<<<T_eff, 256, 256 * sizeof(float)>>>(d_x, eng->enc_final_norm, d_norm, T_eff, D, eng->rms_eps);
    gemm_nt(d_norm, eng->enc_bridge_w, d_enc_dec, T_eff, DD, D);

    // 4. Precompute Cross-Attention K (with k_norm, NO RoPE) and V for all decoder layers!
    int dec_attn_blk = next_pow2_min64(DDh);
    size_t dec_qk_smem = (size_t)dec_attn_blk * sizeof(float);
    size_t cross_layer_stride = (size_t)DH * T_eff * DDh;
    for (int l = 0; l < eng->dec_layers; l++) {
        const auto &w = eng->dec[l];
        bf16 *ck_l = d_ck + l * cross_layer_stride;
        bf16 *cv_l = d_cv + l * cross_layer_stride;
        gemm_nt(d_enc_dec, w.ck_w, d_ctmp, T_eff, DD, DD);
        k_qk_norm_rope<<<T_eff * DH, dec_attn_blk, dec_qk_smem>>>(d_ctmp, w.ck_norm, ck_l, T_eff, DH, DDh, 0, eng->rope_theta, eng->rms_eps, false);
        gemm_nt(d_enc_dec, w.cv_w, d_ctmp, T_eff, DD, DD);
        k_thd_to_htd<<<grid(T_eff * DD), BLK>>>(d_ctmp, cv_l, T_eff, DH, DDh);
    }

    // Check for any asynchronous encoder / cross-attention CUDA launch errors before decoding
    if (cudaGetLastError() != cudaSuccess) {
        fprintf(stderr, "[cohere_cuda] CUDA error after encoder pass: %s\n", cudaGetErrorString(cudaGetLastError()));
        cleanup();
        return -5;
    }

    // 5. Autoregressive Greedy Decoding (prompt + generated tokens)
    size_t self_layer_stride = (size_t)DKV * max_dec_len * DDh;
    size_t dec_attn_smem = (dec_attn_blk + 2 * DDh) * sizeof(float);
    float dec_scale = 1.0f / sqrtf((float)DDh);

    int generated = 0;
    int cur_tok = prompt_ids[0];

    for (int step = 0; step < max_dec_len; step++) {
        if (step < prompt_len) {
            cur_tok = prompt_ids[step];
        }
        // Embedding lookup: async D2D copy row cur_tok [DD] into d_dx (no host sync!)
        if (cudaMemcpyAsync(d_dx, eng->tok_emb + (size_t)cur_tok * DD, (size_t)DD * sizeof(bf16), cudaMemcpyDeviceToDevice) != cudaSuccess) {
            cleanup();
            return -6;
        }

        for (int l = 0; l < eng->dec_layers; l++) {
            const auto &w = eng->dec[l];
            bf16 *sk_l = d_sk_cache + l * self_layer_stride;
            bf16 *sv_l = d_sv_cache + l * self_layer_stride;
            bf16 *ck_l = d_ck + l * cross_layer_stride;
            bf16 *cv_l = d_cv + l * cross_layer_stride;

            // 5a. Causal GQA Self-Attention
            k_rmsnorm<<<1, 256, 256 * sizeof(float)>>>(d_dx, w.self_norm, d_dn, 1, DD, eng->rms_eps);
            gemm_nt(d_dn, w.sq_w, d_da, 1, DD, DD);
            gemm_nt(d_dn, w.sk_w, d_db, 1, DKV * DDh, DD);
            gemm_nt(d_dn, w.sv_w, d_dc, 1, DKV * DDh, DD);
            k_qk_norm_rope<<<DH, dec_attn_blk, dec_qk_smem>>>(d_da, w.sq_norm, d_da, 1, DH, DDh, step, eng->rope_theta, eng->rms_eps, true);
            k_qk_norm_rope<<<DKV, dec_attn_blk, dec_qk_smem>>>(d_db, w.sk_norm, d_db, 1, DKV, DDh, step, eng->rope_theta, eng->rms_eps, true);
            k_kv_cache_write<<<grid(DKV * DDh), BLK>>>(d_db, sk_l, DKV, max_dec_len, DDh, step);
            k_kv_cache_write<<<grid(DKV * DDh), BLK>>>(d_dc, sv_l, DKV, max_dec_len, DDh, step);
            k_attention_cached<<<DH, dec_attn_blk, dec_attn_smem>>>(d_da, sk_l, sv_l, d_db, DH, DKV, 1, step + 1, max_dec_len, DDh, dec_scale);
            gemm_nt(d_db, w.so_w, d_dc, 1, DD, DD);
            k_residual_add<<<grid(DD), BLK>>>(d_dx, d_dc, 1.0f, DD);

            // 5b. Cross-Attention over encoder output (NO RoPE!)
            k_rmsnorm<<<1, 256, 256 * sizeof(float)>>>(d_dx, w.cross_norm, d_dn, 1, DD, eng->rms_eps);
            gemm_nt(d_dn, w.cq_w, d_da, 1, DD, DD);
            k_qk_norm_rope<<<DH, dec_attn_blk, dec_qk_smem>>>(d_da, w.cq_norm, d_da, 1, DH, DDh, 0, eng->rope_theta, eng->rms_eps, false);
            k_attention<<<DH, dec_attn_blk, dec_attn_smem>>>(d_da, ck_l, cv_l, d_db, DH, DH, 1, T_eff, DDh, dec_scale, false, 0);
            gemm_nt(d_db, w.co_w, d_dc, 1, DD, DD);
            k_residual_add<<<grid(DD), BLK>>>(d_dx, d_dc, 1.0f, DD);

            // 5c. SwiGLU FFN (no bias)
            k_rmsnorm<<<1, 256, 256 * sizeof(float)>>>(d_dx, w.ffn_norm, d_dn, 1, DD, eng->rms_eps);
            gemm_nt(d_dn, w.fg_w, d_da, 1, DFF, DD);
            gemm_nt(d_dn, w.fu_w, d_db, 1, DFF, DD);
            k_swiglu<<<grid(DFF), BLK>>>(d_da, nullptr, d_db, nullptr, d_da, 1, DFF);
            gemm_nt(d_da, w.fd_w, d_dc, 1, DD, DFF);
            k_residual_add<<<grid(DD), BLK>>>(d_dx, d_dc, 1.0f, DD);
        }

        // Only run LM head & argmax once we've processed the full prompt!
        if (step >= prompt_len - 1) {
            k_rmsnorm<<<1, 256, 256 * sizeof(float)>>>(d_dx, eng->dec_final_norm, d_dn, 1, DD, eng->rms_eps);
            gemm_nt(d_dn, eng->tok_emb, d_logits, 1, eng->vocab_size, DD);
            k_argmax<<<1, 256, 256 * (sizeof(float) + sizeof(int))>>>(d_logits, eng->vocab_size, d_argmax);
            int next_tok = eos_id;
            cudaError_t err = cudaMemcpy(&next_tok, d_argmax, sizeof(int), cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) {
                fprintf(stderr, "[cohere_cuda] CUDA error during decoding: %s\n", cudaGetErrorString(err));
                cleanup();
                return -7;
            }
            if (next_tok == eos_id) break;
            if (generated < max_out) {
                out_tokens[generated++] = next_tok;
            }
            cur_tok = next_tok;
            if (generated >= max_new_tokens) break;
        }
    }

    cleanup();
    return generated;
}

} // extern "C"
