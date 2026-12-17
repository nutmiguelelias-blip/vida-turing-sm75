/*
 * vida_turing_sm75.cu - Kernels CUDA para NVIDIA Turing (GTX 1650, sm_75)
 *
 * Arquitectura objetivo: TU117 (sm_75, FP16 nativo __half2 + INT8 __dp4a, sin BF16/FP8).
 * Compilacion cuando nvcc (CUDA Toolkit 12.4/12.6/12.8) este disponible:
 *   nvcc -O3 -arch=sm_75 -use_fast_math --shared -Xcompiler "/MD" ^
 *        -o vida_turing_sm75.dll vida_turing_sm75.cu
 *
 * Formato binario identico a native/vida_pack_avx2.c:
 *   - Pesos INT3 densos (32 pesos -> 3 uint32_t = 96 bits, 3.00 bpw)
 *   - Niveles simetricos impares c = 2*q - 7 en {-7,-5,-3,-1,+1,+3,+5,+7}
 *   - Bitmap VIDA AskLargest 1-bit por bloque 2x2 (tile_cols=2) o 2x4 (tile_cols=4)
 *   - Escalas por grupo en __half: step_lo (prudente) y step_hi (cascada)
 */

#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <stdint.h>
#else
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long size_t;
#endif
#include <cuda_fp16.h>

#ifdef _WIN32
#define CUDA_EXPORT extern "C" __declspec(dllexport)
#else
#define CUDA_EXPORT extern "C"
#endif

__device__ __forceinline__ int unpack_int3_at(const uint32_t* __restrict__ w3, int idx) {
    // idx in [0, 31], 3 bits por peso -> offset en [0, 93]
    int bit_pos = idx * 3;
    int word_idx = bit_pos >> 5;
    int shift = bit_pos & 31;
    uint32_t v = w3[word_idx] >> shift;
    if (shift > 29) {
        v |= w3[word_idx + 1] << (32 - shift);
    }
    return (int)(v & 7u);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

/*
 * Kernel 1: Dequant-GEMV fusionado con __half2 para Turing sm_75 (batch=1 / decode).
 *
 * Cada warp (32 hilos) calcula 2 filas consecutivas (par 2*rp, 2*rp+1) para compartir
 * exactamente la lectura de bitmap VIDA 1-bit y activaciones X[K] en __half2!
 *
 * Grid:  (M / 2, batch_size, 1)
 * Block: (32, 1, 1)
 */
extern "C" __global__ void vida_dequant_gemv_half2_sm75(
    const uint32_t* __restrict__ packed_w,   // [M, K/32 * 3]
    const uint8_t*  __restrict__ bitmap,     // [(M/2) * (K/tile_cols) / 8]
    const __half*   __restrict__ scales_lo,  // [(M/2) * (K/group_cols)]
    const __half*   __restrict__ scales_hi,  // [(M/2) * (K/group_cols)]
    const __half*   __restrict__ X,          // [B, K]
    __half*         __restrict__ Y,          // [B, M]
    int M,
    int K,
    int group_cols,
    int tile_cols
) {
    int rp = blockIdx.x;
    int b  = blockIdx.y;
    int lane = threadIdx.x; // 0..31

    if (rp * 2 >= M) return;

    int row0 = rp * 2;
    int row1 = (row0 + 1 < M) ? (row0 + 1) : row0;
    int chunks_per_row = K / 32;
    int groups_per_pair = K / group_cols;
    int tiles_per_group = group_cols / tile_cols;
    int tiles_per_32 = 32 / tile_cols;

    const uint32_t* w_r0 = packed_w + (size_t)row0 * chunks_per_row * 3;
    const uint32_t* w_r1 = packed_w + (size_t)row1 * chunks_per_row * 3;
    const __half*   x_b  = X + (size_t)b * K;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    // Cada iteracion procesa 1 grupo de columnas (group_cols) repartido en chunks de 32 cols.
    // Los 32 hilos del warp leen cada peso lane-por-lane dentro del chunk de 32 columnas.
    for (int gp = 0; gp < groups_per_pair; ++gp) {
        size_t g_idx = (size_t)rp * groups_per_pair + gp;
        float s_lo = __half2float(scales_lo[g_idx]);
        float s_hi = __half2float(scales_hi[g_idx]);

        int c_start = gp * group_cols;
        int chunks32 = group_cols / 32;

        float g_acc0 = 0.0f;
        float g_acc1 = 0.0f;

        for (int ch = 0; ch < chunks32; ++ch) {
            int chunk_idx = (c_start / 32) + ch;
            const uint32_t* cw0 = w_r0 + chunk_idx * 3;
            const uint32_t* cw1 = w_r1 + chunk_idx * 3;

            // Carga colaborativa del chunk de 3 palabras por warp (lane 0..2) o __ldg directo
            uint32_t p0_0 = __ldg(cw0 + 0), p0_1 = __ldg(cw0 + 1), p0_2 = __ldg(cw0 + 2);
            uint32_t p1_0 = __ldg(cw1 + 0), p1_1 = __ldg(cw1 + 1), p1_2 = __ldg(cw1 + 2);

            uint32_t words0[3] = { p0_0, p0_1, p0_2 };
            uint32_t words1[3] = { p1_0, p1_1, p1_2 };

            int q0 = unpack_int3_at(words0, lane);
            int q1 = unpack_int3_at(words1, lane);

            int lt = lane / tile_cols;
            size_t bit_idx = g_idx * tiles_per_group + (size_t)ch * tiles_per_32 + lt;
            uint8_t is_hi = (bitmap[bit_idx >> 3] >> (bit_idx & 7u)) & 1u;
            float sc = is_hi ? s_hi : s_lo;

            float xv = __half2float(__ldg(x_b + c_start + ch * 32 + lane));
            float w0_f = (float)(2 * q0 - 7) * sc;
            float w1_f = (float)(2 * q1 - 7) * sc;

            // Uso emparejado __half2 donde aplica; acumulacion en FP32 estable en Turing
            __half2 h_w = __floats2half2_rn(w0_f, w1_f);
            __half2 h_x = __floats2half2_rn(xv, xv);
            __half2 h_p = __hmul2(h_w, h_x);
            g_acc0 += __low2float(h_p);
            g_acc1 += __high2float(h_p);
        }

        acc0 += g_acc0;
        acc1 += g_acc1;
    }

    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);

    if (lane == 0) {
        Y[(size_t)b * M + row0] = __float2half(acc0);
        if (row0 + 1 < M) {
            Y[(size_t)b * M + row1] = __float2half(acc1);
        }
    }
}

/*
 * Kernel 2: Dequant-GEMV INT8 nativo con __dp4a (Turing sm_75, 4 MACs INT8 por instruccion).
 *
 * Separa acumulacion entera por grupo en acc_lo (bitmap=0) y acc_hi (bitmap=1),
 * ejecutando __dp4a(x_packed4, w_packed4_masked, acc) sin conversiones float por peso.
 *
 * X_q: [B, K] en int8_t, X_scale: [B] float (o por grupo)
 */
extern "C" __global__ void vida_dequant_gemv_dp4a_sm75(
    const uint32_t* __restrict__ packed_w,
    const uint8_t*  __restrict__ bitmap,
    const __half*   __restrict__ scales_lo,
    const __half*   __restrict__ scales_hi,
    const int8_t*   __restrict__ X_q,        // [B, K]
    const float*    __restrict__ X_scale,    // [B]
    __half*         __restrict__ Y,          // [B, M]
    int M,
    int K,
    int group_cols,
    int tile_cols
) {
    int rp = blockIdx.x;
    int b  = blockIdx.y;
    int lane = threadIdx.x;

    if (rp * 2 >= M) return;

    int row0 = rp * 2;
    int row1 = (row0 + 1 < M) ? (row0 + 1) : row0;
    int chunks_per_row = K / 32;
    int groups_per_pair = K / group_cols;
    int tiles_per_group = group_cols / tile_cols;
    int tiles_per_32 = 32 / tile_cols;

    const uint32_t* w_r0 = packed_w + (size_t)row0 * chunks_per_row * 3;
    const uint32_t* w_r1 = packed_w + (size_t)row1 * chunks_per_row * 3;
    const int32_t*  xq4  = reinterpret_cast<const int32_t*>(X_q + (size_t)b * K);
    float sx = X_scale[b];

    float total0 = 0.0f;
    float total1 = 0.0f;

    // 8 hilos del warp (lane < 8) procesan 4 pesos cada uno por chunk de 32 (32 pesos totales),
    // o todos los 32 hilos procesan 4 chunks de 32 (128 cols) por paso.
    for (int gp = 0; gp < groups_per_pair; ++gp) {
        size_t g_idx = (size_t)rp * groups_per_pair + gp;
        float s_lo = __half2float(scales_lo[g_idx]) * sx;
        float s_hi = __half2float(scales_hi[g_idx]) * sx;

        int c_start = gp * group_cols;
        int chunks32 = group_cols / 32;

        int acc0_lo = 0, acc0_hi = 0;
        int acc1_lo = 0, acc1_hi = 0;

        // Cada hilo toma sub-bloque de 4 columnas: sub4_idx = ch * 8 + (lane & 7) si lane < 8
        for (int ch = lane >> 3; ch < chunks32; ch += 4) {
            int sub4 = lane & 7; // 0..7 dentro de los 32 pesos del chunk
            int chunk_idx = (c_start / 32) + ch;
            const uint32_t* cw0 = w_r0 + chunk_idx * 3;
            const uint32_t* cw1 = w_r1 + chunk_idx * 3;

            uint32_t words0[3] = { __ldg(cw0), __ldg(cw0 + 1), __ldg(cw0 + 2) };
            uint32_t words1[3] = { __ldg(cw1), __ldg(cw1 + 1), __ldg(cw1 + 2) };

            int32_t x4 = __ldg(xq4 + chunk_idx * 8 + sub4);

            int32_t w0_lo = 0, w0_hi = 0;
            int32_t w1_lo = 0, w1_hi = 0;

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int col_in_32 = sub4 * 4 + k;
                int8_t c0 = (int8_t)(2 * unpack_int3_at(words0, col_in_32) - 7);
                int8_t c1 = (int8_t)(2 * unpack_int3_at(words1, col_in_32) - 7);

                int lt = col_in_32 / tile_cols;
                size_t bit_idx = g_idx * tiles_per_group + (size_t)ch * tiles_per_32 + lt;
                uint8_t is_hi = (bitmap[bit_idx >> 3] >> (bit_idx & 7u)) & 1u;

                int shift = k * 8;
                uint32_t b0 = ((uint32_t)(uint8_t)c0) << shift;
                uint32_t b1 = ((uint32_t)(uint8_t)c1) << shift;
                if (is_hi) {
                    w0_hi |= (int32_t)b0;
                    w1_hi |= (int32_t)b1;
                } else {
                    w0_lo |= (int32_t)b0;
                    w1_lo |= (int32_t)b1;
                }
            }

            acc0_lo = __dp4a(x4, w0_lo, acc0_lo);
            acc0_hi = __dp4a(x4, w0_hi, acc0_hi);
            acc1_lo = __dp4a(x4, w1_lo, acc1_lo);
            acc1_hi = __dp4a(x4, w1_hi, acc1_hi);
        }

        total0 += (float)acc0_lo * s_lo + (float)acc0_hi * s_hi;
        total1 += (float)acc1_lo * s_lo + (float)acc1_hi * s_hi;
    }

    total0 = warp_reduce_sum(total0);
    total1 = warp_reduce_sum(total1);

    if (lane == 0) {
        Y[(size_t)b * M + row0] = __float2half(total0);
        if (row0 + 1 < M) {
            Y[(size_t)b * M + row1] = __float2half(total1);
        }
    }
}

#ifndef __CUDACC_RTC__
CUDA_EXPORT int vida_launch_gemv_half2_sm75(
    const uint32_t* packed_w,
    const uint8_t* bitmap,
    const void* scales_lo,
    const void* scales_hi,
    const void* X,
    void* Y,
    int M, int K, int B, int group_cols, int tile_cols,
    cudaStream_t stream
) {
    dim3 grid((M + 1) / 2, B, 1);
    dim3 block(32, 1, 1);
    vida_dequant_gemv_half2_sm75<<<grid, block, 0, stream>>>(
        packed_w, bitmap,
        (const __half*)scales_lo, (const __half*)scales_hi,
        (const __half*)X, (__half*)Y,
        M, K, group_cols, tile_cols
    );
    return (int)cudaGetLastError();
}

CUDA_EXPORT int vida_launch_gemv_dp4a_sm75(
    const uint32_t* packed_w,
    const uint8_t* bitmap,
    const void* scales_lo,
    const void* scales_hi,
    const int8_t* X_q,
    const float* X_scale,
    void* Y,
    int M, int K, int B, int group_cols, int tile_cols,
    cudaStream_t stream
) {
    dim3 grid((M + 1) / 2, B, 1);
    dim3 block(32, 1, 1);
    vida_dequant_gemv_dp4a_sm75<<<grid, block, 0, stream>>>(
        packed_w, bitmap,
        (const __half*)scales_lo, (const __half*)scales_hi,
        X_q, X_scale, (__half*)Y,
        M, K, group_cols, tile_cols
    );
    return (int)cudaGetLastError();
}
#endif

/*
 * Kernel 3: Desempaquetado rapido a __half2 en VRAM para ejecutar cuBLAS/PyTorch FP16 o
 * inspeccion directa en Turing sm_75 (1 hilo por bloque de 2 pesos en fila par/impar).
 */
extern "C" __global__ void vida_unpack_to_half_sm75(
    const uint32_t* __restrict__ packed_w,
    const uint8_t*  __restrict__ bitmap,
    const __half*   __restrict__ scales_lo,
    const __half*   __restrict__ scales_hi,
    __half*         __restrict__ W_out,
    int M,
    int K,
    int group_cols,
    int tile_cols
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int rp  = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= K || rp * 2 >= M) return;

    int row0 = rp * 2;
    int row1 = row0 + 1;
    int ch = col / 32;
    int lane32 = col & 31;
    int chunks_per_row = K / 32;

    const uint32_t* cw0 = packed_w + ((size_t)row0 * chunks_per_row + ch) * 3;
    int q0 = unpack_int3_at(cw0, lane32);

    int gp = col / group_cols;
    int groups_per_pair = K / group_cols;
    size_t g_idx = (size_t)rp * groups_per_pair + gp;

    int t_idx = col / tile_cols;
    size_t bit_idx = (size_t)rp * (K / tile_cols) + t_idx;
    uint8_t is_hi = (bitmap[bit_idx >> 3] >> (bit_idx & 7u)) & 1u;
    float sc = __half2float(is_hi ? scales_hi[g_idx] : scales_lo[g_idx]);

    W_out[(size_t)row0 * K + col] = __float2half((float)(2 * q0 - 7) * sc);
    if (row1 < M) {
        const uint32_t* cw1 = packed_w + ((size_t)row1 * chunks_per_row + ch) * 3;
        int q1 = unpack_int3_at(cw1, lane32);
        W_out[(size_t)row1 * K + col] = __float2half((float)(2 * q1 - 7) * sc);
    }
}

/*
 * Kernel 4: Dequant-GEMM INT8 __dp4a en mosaico (shared memory) para prefill B >= 16 en sm_75.
 * Aprovecha los ~9.8 TOPS INT8 nativos de TU117 cuando B >= 16 (compute-bound).
 * Cada bloque calcula un tile de salida [BM=16, BN=16] acumulando sub-bloques BK=64 via __dp4a.
 */
extern "C" __global__ void vida_dequant_gemm_dp4a_tiled_sm75(
    const uint32_t* __restrict__ packed_w,
    const uint8_t*  __restrict__ bitmap,
    const __half*   __restrict__ scales_lo,
    const __half*   __restrict__ scales_hi,
    const int8_t*   __restrict__ X_q,       // [B, K]
    const float*    __restrict__ X_scale,   // [B]
    __half*         __restrict__ Y,         // [B, M]
    int M,
    int K,
    int B,
    int group_cols,
    int tile_cols
) {
    constexpr int BM = 16;
    constexpr int BN = 16;
    constexpr int BK = 64;

    __shared__ int32_t smem_X[BM][BK / 4];
    __shared__ int32_t smem_W_lo[BN][BK / 4];
    __shared__ int32_t smem_W_hi[BN][BK / 4];

    int row_base = blockIdx.x * BN;
    int tok_base = blockIdx.y * BM;
    int tx = threadIdx.x; // 0..15 (columna de salida o k4)
    int ty = threadIdx.y; // 0..15 (token o fila)

    int global_tok = tok_base + ty;
    int global_row = row_base + tx;
    int chunks_per_row = K / 32;
    int groups_per_pair = K / group_cols;
    int tiles_per_rowpair = K / tile_cols;

    float acc_fp32 = 0.0f;

    // Iteramos en grupos para poder aplicar s_lo / s_hi exactamente al final de cada grupo
    for (int gp = 0; gp < groups_per_pair; ++gp) {
        int c_start = gp * group_cols;
        int acc_lo = 0;
        int acc_hi = 0;

        for (int k_off = 0; k_off < group_cols; k_off += BK) {
            int col_base = c_start + k_off;
            // Carga cooperativa de 16 x 16 palabras int32 (cada una = 4 x int8)
            // ty in 0..15 -> fila/token; tx in 0..15 -> palabra k4 (0..15 dentro de BK=64)
            if (global_tok < B) {
                const int32_t* x4p = reinterpret_cast<const int32_t*>(X_q + (size_t)global_tok * K + col_base);
                smem_X[ty][tx] = __ldg(x4p + tx);
            } else {
                smem_X[ty][tx] = 0;
            }

            int w_row = row_base + ty;
            if (w_row < M) {
                int rp = w_row >> 1;
                int ch = (col_base + tx * 4) / 32;
                int sub4_in_32 = ((col_base + tx * 4) & 31) >> 2;
                const uint32_t* cw = packed_w + ((size_t)w_row * chunks_per_row + ch) * 3;
                uint32_t words[3] = { __ldg(cw), __ldg(cw + 1), __ldg(cw + 2) };

                int32_t w_lo = 0, w_hi = 0;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int col32 = sub4_in_32 * 4 + k;
                    int8_t cv = (int8_t)(2 * unpack_int3_at(words, col32) - 7);
                    int col_abs = col_base + tx * 4 + k;
                    size_t bit_idx = (size_t)rp * tiles_per_rowpair + (col_abs / tile_cols);
                    uint8_t is_hi = (bitmap[bit_idx >> 3] >> (bit_idx & 7u)) & 1u;
                    uint32_t b = ((uint32_t)(uint8_t)cv) << (k * 8);
                    if (is_hi) w_hi |= (int32_t)b;
                    else       w_lo |= (int32_t)b;
                }
                smem_W_lo[ty][tx] = w_lo;
                smem_W_hi[ty][tx] = w_hi;
            } else {
                smem_W_lo[ty][tx] = 0;
                smem_W_hi[ty][tx] = 0;
            }
            __syncthreads();

            #pragma unroll
            for (int k4 = 0; k4 < BK / 4; ++k4) {
                int32_t xv = smem_X[ty][k4];
                acc_lo = __dp4a(xv, smem_W_lo[tx][k4], acc_lo);
                acc_hi = __dp4a(xv, smem_W_hi[tx][k4], acc_hi);
            }
            __syncthreads();
        }

        if (global_tok < B && global_row < M) {
            size_t g_idx = (size_t)(global_row >> 1) * groups_per_pair + gp;
            float s_lo = __half2float(scales_lo[g_idx]);
            float s_hi = __half2float(scales_hi[g_idx]);
            acc_fp32 += (float)acc_lo * s_lo + (float)acc_hi * s_hi;
        }
    }

    if (global_tok < B && global_row < M) {
        Y[(size_t)global_tok * M + global_row] = __float2half(acc_fp32 * X_scale[global_tok]);
    }
}

#ifndef __CUDACC_RTC__
CUDA_EXPORT int vida_launch_gemm_dp4a_tiled_sm75(
    const uint32_t* packed_w,
    const uint8_t* bitmap,
    const void* scales_lo,
    const void* scales_hi,
    const int8_t* X_q,
    const float* X_scale,
    void* Y,
    int M, int K, int B, int group_cols, int tile_cols,
    cudaStream_t stream
) {
    dim3 grid((M + 15) / 16, (B + 15) / 16, 1);
    dim3 block(16, 16, 1);
    vida_dequant_gemm_dp4a_tiled_sm75<<<grid, block, 0, stream>>>(
        packed_w, bitmap,
        (const __half*)scales_lo, (const __half*)scales_hi,
        X_q, X_scale, (__half*)Y,
        M, K, B, group_cols, tile_cols
    );
    return (int)cudaGetLastError();
}
#endif
