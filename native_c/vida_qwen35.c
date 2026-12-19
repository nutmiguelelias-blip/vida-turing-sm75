/*
 * vida_qwen35.c - 100% Pure Native C11 Terminal Inference Engine for Qwen/Qwen3.5-4B (VIDA-Turing v0.4.2)
 *
 * ZERO Python, ZERO PyTorch, ZERO cuBLAS at runtime.
 * Dynamically loads nvcuda.dll via LoadLibraryA + Win32 mmap (.vidac) + CUDA Graphs + pure-C Byte-Level BPE (.vidatok).
 *
 * Modes:
 *   bin\vida_qwen35.exe --selftest
 *   bin\vida_qwen35.exe -p "<prompt>" [--max-tokens N] [--temp T] [--top-p P] [--no-think]
 *   bin\vida_qwen35.exe --chat [--no-think] [--max-tokens N] [--temp T] [--top-p P]
 *   bin\vida_qwen35.exe --cpu-check
 */

#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vidac_format.h"
#include "cuda_kernels_c.h"
#include "bpe_tokenizer.h"
#include "avx2_cpu_backend.h"

/* ============================================================================
 * 1. Dynamic CUDA Driver API (nvcuda.dll) - Zero CUDA SDK / Link Dependency
 * ============================================================================ */

typedef int      CUresult;
typedef int      CUdevice;
typedef void    *CUcontext;
typedef void    *CUmodule;
typedef void    *CUfunction;
typedef void    *CUstream;
typedef void    *CUgraph;
typedef void    *CUgraphNode;
typedef void    *CUgraphExec;
typedef uint64_t CUdeviceptr;

#define CUDA_SUCCESS            0
#define CU_CTX_SCHED_SPIN       1u
#define CU_STREAM_NON_BLOCKING  1u

typedef struct CUDA_KERNEL_NODE_PARAMS_V1 {
    CUfunction   func;
    unsigned int gridDimX;
    unsigned int gridDimY;
    unsigned int gridDimZ;
    unsigned int blockDimX;
    unsigned int blockDimY;
    unsigned int blockDimZ;
    unsigned int sharedMemBytes;
    void       **kernelParams;
    void       **extra;
} CUDA_KERNEL_NODE_PARAMS_V1;

typedef CUresult (WINAPI *PFN_cuInit)(unsigned int Flags);
typedef CUresult (WINAPI *PFN_cuDeviceGet)(CUdevice *device, int ordinal);
typedef CUresult (WINAPI *PFN_cuDeviceGetName)(char *name, int len, CUdevice dev);
typedef CUresult (WINAPI *PFN_cuCtxCreate_v2)(CUcontext *pctx, unsigned int flags, CUdevice dev);
typedef CUresult (WINAPI *PFN_cuCtxDestroy_v2)(CUcontext ctx);
typedef CUresult (WINAPI *PFN_cuMemGetInfo_v2)(size_t *free_b, size_t *total_b);
typedef CUresult (WINAPI *PFN_cuMemAlloc_v2)(CUdeviceptr *dptr, size_t bytesize);
typedef CUresult (WINAPI *PFN_cuMemFree_v2)(CUdeviceptr dptr);
typedef CUresult (WINAPI *PFN_cuMemcpyHtoD_v2)(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount);
typedef CUresult (WINAPI *PFN_cuMemcpyDtoH_v2)(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount);
typedef CUresult (WINAPI *PFN_cuMemcpyDtoHAsync_v2)(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream);
typedef CUresult (WINAPI *PFN_cuMemHostAlloc)(void **pp, size_t bytesize, unsigned int Flags);
typedef CUresult (WINAPI *PFN_cuMemFreeHost)(void *p);
typedef CUresult (WINAPI *PFN_cuMemsetD8_v2)(CUdeviceptr dstDevice, unsigned char uc, size_t N);
typedef CUresult (WINAPI *PFN_cuModuleLoadData)(CUmodule *module, const void *image);
typedef CUresult (WINAPI *PFN_cuModuleUnload)(CUmodule hmod);
typedef CUresult (WINAPI *PFN_cuModuleGetFunction)(CUfunction *hfunc, CUmodule hmod, const char *name);
typedef CUresult (WINAPI *PFN_cuLaunchKernel)(
    CUfunction f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes, CUstream hStream,
    void **kernelParams, void **extra);
typedef CUresult (WINAPI *PFN_cuCtxSynchronize)(void);
typedef CUresult (WINAPI *PFN_cuStreamCreate)(CUstream *phStream, unsigned int Flags);
typedef CUresult (WINAPI *PFN_cuStreamDestroy_v2)(CUstream hStream);
typedef CUresult (WINAPI *PFN_cuStreamSynchronize)(CUstream hStream);
typedef CUresult (WINAPI *PFN_cuGraphCreate)(CUgraph *phGraph, unsigned int flags);
typedef CUresult (WINAPI *PFN_cuGraphDestroy)(CUgraph hGraph);
typedef CUresult (WINAPI *PFN_cuGraphAddKernelNode)(
    CUgraphNode *phGraphNode, CUgraph hGraph,
    const CUgraphNode *dependencies, size_t numDependencies,
    const CUDA_KERNEL_NODE_PARAMS_V1 *nodeParams);
typedef CUresult (WINAPI *PFN_cuGraphInstantiateWithFlags)(
    CUgraphExec *phGraphExec, CUgraph hGraph, unsigned long long flags);
typedef CUresult (WINAPI *PFN_cuGraphExecKernelNodeSetParams)(
    CUgraphExec hGraphExec, CUgraphNode hNode,
    const CUDA_KERNEL_NODE_PARAMS_V1 *nodeParams);
typedef CUresult (WINAPI *PFN_cuGraphLaunch)(CUgraphExec hGraphExec, CUstream hStream);
typedef CUresult (WINAPI *PFN_cuGraphExecDestroy)(CUgraphExec hGraphExec);

typedef struct CudaDriver {
    HMODULE                            dll;
    PFN_cuInit                         cuInit;
    PFN_cuDeviceGet                    cuDeviceGet;
    PFN_cuDeviceGetName                cuDeviceGetName;
    PFN_cuCtxCreate_v2                 cuCtxCreate;
    PFN_cuCtxDestroy_v2                cuCtxDestroy;
    PFN_cuMemGetInfo_v2                cuMemGetInfo;
    PFN_cuMemAlloc_v2                  cuMemAlloc;
    PFN_cuMemFree_v2                   cuMemFree;
    PFN_cuMemcpyHtoD_v2                cuMemcpyHtoD;
    PFN_cuMemcpyDtoH_v2                cuMemcpyDtoH;
    PFN_cuMemcpyDtoHAsync_v2           cuMemcpyDtoHAsync;
    PFN_cuMemHostAlloc                 cuMemHostAlloc;
    PFN_cuMemFreeHost                  cuMemFreeHost;
    PFN_cuMemsetD8_v2                  cuMemsetD8;
    PFN_cuModuleLoadData               cuModuleLoadData;
    PFN_cuModuleUnload                 cuModuleUnload;
    PFN_cuModuleGetFunction            cuModuleGetFunction;
    PFN_cuLaunchKernel                 cuLaunchKernel;
    PFN_cuCtxSynchronize               cuCtxSynchronize;
    PFN_cuStreamCreate                 cuStreamCreate;
    PFN_cuStreamDestroy_v2             cuStreamDestroy;
    PFN_cuStreamSynchronize            cuStreamSynchronize;
    PFN_cuGraphCreate                  cuGraphCreate;
    PFN_cuGraphDestroy                 cuGraphDestroy;
    PFN_cuGraphAddKernelNode           cuGraphAddKernelNode;
    PFN_cuGraphInstantiateWithFlags    cuGraphInstantiateWithFlags;
    PFN_cuGraphExecKernelNodeSetParams cuGraphExecKernelNodeSetParams;
    PFN_cuGraphLaunch                  cuGraphLaunch;
    PFN_cuGraphExecDestroy             cuGraphExecDestroy;

    CUdevice   dev;
    CUcontext  ctx;
    CUstream   stream;
    CUmodule   mod;
    char       gpu_name[128];
    int        has_graphs;

    /* 13 kernel handles */
    CUfunction k_fwht_256;
    CUfunction k_e2b_gemv;
    CUfunction k_int4_gemv;
    CUfunction k_rmsnorm;
    CUfunction k_silu_mul;
    CUfunction k_conv1d_silu;
    CUfunction k_gated_delta;
    CUfunction k_int4_embed;
    CUfunction k_fp16_gemv;
    CUfunction k_add_inplace;
    CUfunction k_fa_prep_rope_kv;
    CUfunction k_fa_gqa_gate;
    CUfunction k_argmax_f16;
} CudaDriver;

#define CU_CHECK(expr, msg) do { \
    CUresult _r = (expr); \
    if (_r != CUDA_SUCCESS) { \
        fprintf(stderr, "[cuda] ERROR %d at %s\n", _r, (msg)); \
        return -1; \
    } \
} while (0)

static int cuda_driver_init(CudaDriver *cu, const char *cubin_path, size_t min_free_mib) {
    memset(cu, 0, sizeof(*cu));
    cu->dll = LoadLibraryA("nvcuda.dll");
    if (!cu->dll) {
        fprintf(stderr, "[cuda] ERROR: cannot load nvcuda.dll (Win32 err=%lu)\n", GetLastError());
        return -1;
    }

#define LOAD_SYM(field, name) do { \
    cu->field = (PFN_##name)(void *)GetProcAddress(cu->dll, #name); \
    if (!cu->field) { \
        fprintf(stderr, "[cuda] ERROR: missing symbol %s in nvcuda.dll\n", #name); \
        return -1; \
    } \
} while (0)

#define LOAD_OPT(field, name) do { \
    cu->field = (PFN_##name)(void *)GetProcAddress(cu->dll, #name); \
} while (0)

    LOAD_SYM(cuInit,              cuInit);
    LOAD_SYM(cuDeviceGet,         cuDeviceGet);
    LOAD_SYM(cuDeviceGetName,     cuDeviceGetName);
    LOAD_SYM(cuCtxCreate,         cuCtxCreate_v2);
    LOAD_SYM(cuCtxDestroy,        cuCtxDestroy_v2);
    LOAD_SYM(cuMemGetInfo,        cuMemGetInfo_v2);
    LOAD_SYM(cuMemAlloc,          cuMemAlloc_v2);
    LOAD_SYM(cuMemFree,           cuMemFree_v2);
    LOAD_SYM(cuMemcpyHtoD,        cuMemcpyHtoD_v2);
    LOAD_SYM(cuMemcpyDtoH,        cuMemcpyDtoH_v2);
    LOAD_SYM(cuMemsetD8,          cuMemsetD8_v2);
    LOAD_SYM(cuModuleLoadData,    cuModuleLoadData);
    LOAD_SYM(cuModuleUnload,      cuModuleUnload);
    LOAD_SYM(cuModuleGetFunction, cuModuleGetFunction);
    LOAD_SYM(cuLaunchKernel,      cuLaunchKernel);
    LOAD_SYM(cuCtxSynchronize,    cuCtxSynchronize);

    LOAD_OPT(cuMemcpyDtoHAsync,              cuMemcpyDtoHAsync_v2);
    LOAD_OPT(cuMemHostAlloc,                 cuMemHostAlloc);
    LOAD_OPT(cuMemFreeHost,                  cuMemFreeHost);
    LOAD_OPT(cuStreamCreate,                 cuStreamCreate);
    LOAD_OPT(cuStreamDestroy,                cuStreamDestroy_v2);
    LOAD_OPT(cuStreamSynchronize,            cuStreamSynchronize);
    LOAD_OPT(cuGraphCreate,                  cuGraphCreate);
    LOAD_OPT(cuGraphDestroy,                 cuGraphDestroy);
    LOAD_OPT(cuGraphAddKernelNode,           cuGraphAddKernelNode);
    LOAD_OPT(cuGraphInstantiateWithFlags,    cuGraphInstantiateWithFlags);
    LOAD_OPT(cuGraphExecKernelNodeSetParams, cuGraphExecKernelNodeSetParams);
    LOAD_OPT(cuGraphLaunch,                  cuGraphLaunch);
    LOAD_OPT(cuGraphExecDestroy,             cuGraphExecDestroy);

    cu->has_graphs = (cu->cuStreamCreate && cu->cuStreamDestroy && cu->cuStreamSynchronize &&
                      cu->cuGraphCreate && cu->cuGraphDestroy && cu->cuGraphAddKernelNode &&
                      cu->cuGraphInstantiateWithFlags && cu->cuGraphExecKernelNodeSetParams &&
                      cu->cuGraphLaunch && cu->cuGraphExecDestroy) ? 1 : 0;
#undef LOAD_SYM
#undef LOAD_OPT

    CU_CHECK(cu->cuInit(0), "cuInit");
    CU_CHECK(cu->cuDeviceGet(&cu->dev, 0), "cuDeviceGet");
    if (cu->cuDeviceGetName(cu->gpu_name, (int)sizeof(cu->gpu_name), cu->dev) != CUDA_SUCCESS) {
        snprintf(cu->gpu_name, sizeof(cu->gpu_name), "CUDA Device 0");
    }
    CU_CHECK(cu->cuCtxCreate(&cu->ctx, CU_CTX_SCHED_SPIN, cu->dev), "cuCtxCreate_v2");

    if (cu->cuStreamCreate) {
        CU_CHECK(cu->cuStreamCreate(&cu->stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
    }

    /* Polite GPU Guard: inspect free VRAM before allocating */
    size_t free_b = 0, total_b = 0;
    CU_CHECK(cu->cuMemGetInfo(&free_b, &total_b), "cuMemGetInfo_v2");
    size_t free_mib = free_b / (1024u * 1024u);
    if (free_mib < min_free_mib) {
        fprintf(stderr,
                "[gpu-guard] ABORT: free VRAM %zu MiB < required %zu MiB on %s (total %zu MiB).\n"
                "            Respecting active GPU processes; free VRAM before running resident_full.\n",
                free_mib, min_free_mib, cu->gpu_name, total_b / (1024u * 1024u));
        return -2;
    }

    /* Load cubin into memory and cuModuleLoadData */
    FILE *f = fopen(cubin_path, "rb");
    if (!f) {
        fprintf(stderr, "[cuda] ERROR: cannot open cubin %s\n", cubin_path);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    if (sz <= 0) { fclose(f); return -1; }
    void *cubin_buf = malloc((size_t)sz);
    if (!cubin_buf) { fclose(f); return -1; }
    if (fread(cubin_buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(cubin_buf); fclose(f); return -1;
    }
    fclose(f);

    CUresult mr = cu->cuModuleLoadData(&cu->mod, cubin_buf);
    free(cubin_buf);
    if (mr != CUDA_SUCCESS) {
        fprintf(stderr, "[cuda] ERROR %d loading cubin %s\n", mr, cubin_path);
        return -1;
    }

#define LOAD_KERN(field, sym) do { \
    CUresult _kr = cu->cuModuleGetFunction(&cu->field, cu->mod, (sym)); \
    if (_kr != CUDA_SUCCESS) { \
        fprintf(stderr, "[cuda] ERROR %d resolving kernel %s\n", _kr, (sym)); \
        return -1; \
    } \
} while (0)

    LOAD_KERN(k_fwht_256,        KNAME_FWHT_256);
    LOAD_KERN(k_e2b_gemv,        KNAME_VIDA_E2B_GEMV_V3);
    LOAD_KERN(k_int4_gemv,       KNAME_VIDA_INT4_GEMV_V2);
    LOAD_KERN(k_rmsnorm,         KNAME_QWEN35_RMSNORM);
    LOAD_KERN(k_silu_mul,        KNAME_QWEN35_SILU_MUL);
    LOAD_KERN(k_conv1d_silu,     KNAME_QWEN35_CONV1D_SILU_UPDATE);
    LOAD_KERN(k_gated_delta,     KNAME_QWEN35_GATED_DELTA_DECODE);
    LOAD_KERN(k_int4_embed,      KNAME_QWEN35_INT4_EMBED_LOOKUP);
    LOAD_KERN(k_fp16_gemv,       KNAME_QWEN35_FP16_GEMV);
    LOAD_KERN(k_add_inplace,     KNAME_QWEN35_ADD_INPLACE_F16);
    LOAD_KERN(k_fa_prep_rope_kv, KNAME_QWEN35_FA_PREP_ROPE_KV);
    LOAD_KERN(k_fa_gqa_gate,     KNAME_QWEN35_FA_GQA_GATE);
    LOAD_KERN(k_argmax_f16,      KNAME_QWEN35_ARGMAX_F16);
#undef LOAD_KERN

    return 0;
}

static void cuda_driver_shutdown(CudaDriver *cu) {
    if (!cu) return;
    if (cu->stream && cu->cuStreamDestroy) cu->cuStreamDestroy(cu->stream);
    if (cu->mod && cu->cuModuleUnload)     cu->cuModuleUnload(cu->mod);
    if (cu->ctx && cu->cuCtxDestroy)       cu->cuCtxDestroy(cu->ctx);
    if (cu->dll)                           FreeLibrary(cu->dll);
    memset(cu, 0, sizeof(*cu));
}

/* ============================================================================
 * 2. High-Resolution QPC Timer & Utilities
 * ============================================================================ */

static double g_qpc_inv_ms = 0.0;

static void timer_init(void) {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    g_qpc_inv_ms = 1000.0 / (double)f.QuadPart;
}

static inline double now_ms(void) {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * g_qpc_inv_ms;
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : (da > db) ? 1 : 0;
}

/* Minimal Win32 UTF-16 command line parser -> UTF-8 argv (avoids shell32.dll import) */
static int get_utf8_args(int *out_argc, char ***out_argv) {
    const wchar_t *cmd = GetCommandLineW();
    int cap = 32;
    char **argv = (char **)malloc((size_t)cap * sizeof(char *));
    if (!argv) return -1;
    int argc = 0;

    const wchar_t *p = cmd;
    while (*p) {
        while (*p == L' ' || *p == L'\t') p++;
        if (!*p) break;

        size_t wcap = 256;
        size_t wlen = 0;
        wchar_t *wbuf = (wchar_t *)malloc(wcap * sizeof(wchar_t));
        if (!wbuf) return -1;

        int in_quote = 0;
        while (*p) {
            if (!in_quote && (*p == L' ' || *p == L'\t')) break;
            if (*p == L'\\') {
                size_t bs = 0;
                while (*p == L'\\') { bs++; p++; }
                if (*p == L'"') {
                    size_t half = bs / 2;
                    while (wlen + half + 2 >= wcap) { wcap *= 2; wbuf = (wchar_t *)realloc(wbuf, wcap * sizeof(wchar_t)); }
                    for (size_t i = 0; i < half; ++i) wbuf[wlen++] = L'\\';
                    if (bs & 1u) {
                        wbuf[wlen++] = L'"';
                        p++;
                    } else {
                        in_quote = !in_quote;
                        p++;
                    }
                } else {
                    while (wlen + bs + 2 >= wcap) { wcap *= 2; wbuf = (wchar_t *)realloc(wbuf, wcap * sizeof(wchar_t)); }
                    for (size_t i = 0; i < bs; ++i) wbuf[wlen++] = L'\\';
                }
            } else if (*p == L'"') {
                if (in_quote && p[1] == L'"') {
                    if (wlen + 2 >= wcap) { wcap *= 2; wbuf = (wchar_t *)realloc(wbuf, wcap * sizeof(wchar_t)); }
                    wbuf[wlen++] = L'"';
                    p += 2;
                } else {
                    in_quote = !in_quote;
                    p++;
                }
            } else {
                if (wlen + 2 >= wcap) { wcap *= 2; wbuf = (wchar_t *)realloc(wbuf, wcap * sizeof(wchar_t)); }
                wbuf[wlen++] = *p++;
            }
        }
        wbuf[wlen] = L'\0';

        int u8len = WideCharToMultiByte(CP_UTF8, 0, wbuf, (int)wlen, NULL, 0, NULL, NULL);
        char *u8 = (char *)malloc((size_t)u8len + 1);
        WideCharToMultiByte(CP_UTF8, 0, wbuf, (int)wlen, u8, u8len, NULL, NULL);
        u8[u8len] = '\0';
        free(wbuf);

        if (argc >= cap) {
            cap *= 2;
            argv = (char **)realloc(argv, (size_t)cap * sizeof(char *));
        }
        argv[argc++] = u8;
    }

    *out_argc = argc;
    *out_argv = argv;
    return 0;
}

static void free_utf8_args(int argc, char **argv) {
    for (int i = 0; i < argc; ++i) free(argv[i]);
    free(argv);
}

/* Resolve repository root from executable path (handles running from repo root or bin\) */
static void resolve_repo_root(char *out_root, size_t cap) {
    char exe[MAX_PATH];
    DWORD n = GetModuleFileNameA(NULL, exe, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) {
        snprintf(out_root, cap, ".");
        return;
    }
    char *slash = strrchr(exe, '\\');
    if (slash) *slash = '\0';
    size_t len = strlen(exe);
    if (len >= 4 && _stricmp(exe + len - 4, "\\bin") == 0) {
        exe[len - 4] = '\0';
    }
    snprintf(out_root, cap, "%s", exe);
}

/* ============================================================================
 * 3. Model Device Pointers, CUDA Graphs & Engine State
 * ============================================================================ */

typedef struct GpuE2bMatrix {
    CUdeviceptr packed_w;
    CUdeviceptr tile_sel;
    CUdeviceptr scales_s1;
    CUdeviceptr ladder_idx;
    int32_t     M;
    int32_t     K;
} GpuE2bMatrix;

typedef struct GpuInt4Matrix {
    CUdeviceptr packed_i4;
    CUdeviceptr scales;
    int32_t     M;
    int32_t     K;
} GpuInt4Matrix;

typedef struct GpuLayer {
    int         is_full_attn;
    CUdeviceptr input_norm;
    CUdeviceptr post_attn_norm;

    GpuE2bMatrix mlp_gate;
    GpuE2bMatrix mlp_up;
    GpuE2bMatrix mlp_down;

    /* Linear Attention (GatedDeltaNet) */
    GpuE2bMatrix lin_in_qkv;
    GpuE2bMatrix lin_in_z;
    CUdeviceptr  lin_in_a;
    CUdeviceptr  lin_in_b;
    CUdeviceptr  lin_conv1d;
    CUdeviceptr  lin_alog;
    CUdeviceptr  lin_dtbias;
    CUdeviceptr  lin_norm;
    GpuE2bMatrix lin_out;
    CUdeviceptr  conv_state;  /* [8192, 4] fp16 */
    CUdeviceptr  ssm_state;   /* [32, 128, 128] fp32 */

    /* Full Attention (GQA + partial RoPE + sigmoid gate) */
    GpuE2bMatrix fa_q;
    GpuE2bMatrix fa_k;
    GpuE2bMatrix fa_v;
    GpuE2bMatrix fa_o;
    CUdeviceptr  fa_qnorm;
    CUdeviceptr  fa_knorm;
    CUdeviceptr  k_cache;     /* [max_seq, 4, 256] fp16 */
    CUdeviceptr  v_cache;     /* [max_seq, 4, 256] fp16 */
} GpuLayer;

typedef struct StepGraph {
    CUgraph     graph;
    CUgraphExec exec;
    CUgraphNode node_embed;
    CUgraphNode nodes_fa_prep[8];
    CUgraphNode nodes_fa_gqa[8];
    int         fa_layer_ids[8];
    int         num_fa;
    int         ready;
} StepGraph;

typedef struct VidaEngine {
    CudaDriver    cu;
    VidacHeader   hdr;
    int           max_seq;

    /* Single contiguous GPU weights allocation mapped directly from .vidac payload */
    CUdeviceptr   d_weights_base;
    size_t        weights_bytes;

    /* Contiguous state pools */
    CUdeviceptr   d_gdn_state_pool;
    size_t        gdn_state_pool_bytes;
    CUdeviceptr   d_kv_cache_pool;
    size_t        kv_cache_pool_bytes;

    /* Global weights */
    GpuInt4Matrix embed_int4;
    CUdeviceptr   final_norm;
    GpuLayer      layers[VIDAC_MAX_LAYERS];

    /* B=1 scratch workspace on GPU */
    CUdeviceptr   d_scratch_pool;
    size_t        scratch_pool_bytes;
    CUdeviceptr   d_h;          /* [2560] fp16 */
    CUdeviceptr   d_norm;       /* [2560] fp16 */
    CUdeviceptr   d_xrot;       /* [9216] fp16 */
    CUdeviceptr   d_buf_a;      /* [9216] fp16 */
    CUdeviceptr   d_buf_b;      /* [9216] fp16 */
    CUdeviceptr   d_buf_c;      /* [4096] fp16 */
    CUdeviceptr   d_buf_d;      /* [4096] fp16 */
    CUdeviceptr   d_buf_e;      /* [2560] fp16 */
    CUdeviceptr   d_a_out;      /* [32]   fp16 */
    CUdeviceptr   d_b_out;      /* [32]   fp16 */
    CUdeviceptr   d_logits;     /* [248320] fp16 */
    CUdeviceptr   d_argmax_idx; /* [1] int32 */

    /* Pre-compiled CUDA Graphs eliminating WDDM per-kernel launch overhead */
    StepGraph     g_decode;     /* Full 32L + final_norm + INT4 lm_head + argmax */
    StepGraph     g_prefill;    /* Full 32L without lm_head (fast prompt prefill) */

    /* Host logits staging buffer (only used for --selftest or temp > 0) */
    uint16_t     *h_logits_f16;
    float        *h_logits_f32;
    int32_t      *h_argmax_pinned;

    /* Load & VRAM metrics */
    double        mmap_ms;
    double        h2d_ms;
    double        graph_build_ms;
    double        total_load_ms;
    size_t        vram_free_before_mib;
    size_t        vram_free_after_mib;
    size_t        vram_total_mib;
    size_t        vram_allocated_mib;   /* Exact sum of cuMemAlloc bytes */
    size_t        vram_delta_mib;       /* free_before - free_after (process GPU footprint) */
    size_t        vram_system_used_mib; /* total - free_after (includes WDDM OS reserve) */
} VidaEngine;

/* ============================================================================
 * 4. CUDA Graph Builder & Fast Graph Step Execution
 * ============================================================================ */

static int graph_add_node(
    CudaDriver *cu, CUgraph g,
    const CUgraphNode *deps, size_t ndep,
    CUfunction fn, unsigned int gx, unsigned int gy, unsigned int bx,
    void **params, CUgraphNode *out_node)
{
    CUDA_KERNEL_NODE_PARAMS_V1 p;
    p.func           = fn;
    p.gridDimX       = gx;
    p.gridDimY       = gy;
    p.gridDimZ       = 1u;
    p.blockDimX      = bx;
    p.blockDimY      = 1u;
    p.blockDimZ      = 1u;
    p.sharedMemBytes = 0u;
    p.kernelParams   = params;
    p.extra          = NULL;
    return cu->cuGraphAddKernelNode(out_node, g, deps, ndep, &p);
}

static int engine_build_step_graph(VidaEngine *eng, StepGraph *sg, int with_logits) {
    memset(sg, 0, sizeof(*sg));
    CudaDriver *cu = &eng->cu;
    if (!cu->has_graphs) return 0;

    if (cu->cuGraphCreate(&sg->graph, 0u) != CUDA_SUCCESS) return -1;

    const int32_t H          = (int32_t)eng->hdr.hidden_size;
    const int32_t I          = (int32_t)eng->hdr.intermediate_size;
    const int32_t V          = (int32_t)eng->hdr.vocab_size;
    const float   eps        = eng->hdr.rms_eps;
    const int32_t n_rows_1   = 1;
    const int32_t lin_kd     = (int32_t)(eng->hdr.lin_k_heads * eng->hdr.lin_head_dim);
    const int32_t lin_cconv  = (int32_t)((eng->hdr.lin_k_heads * 2u + eng->hdr.lin_v_heads) * eng->hdr.lin_head_dim);
    const int32_t lin_kh     = (int32_t)eng->hdr.lin_k_heads;
    const int32_t lin_vh     = (int32_t)eng->hdr.lin_v_heads;
    const int32_t conv_sl    = (int32_t)eng->hdr.conv_kernel;
    const int32_t fa_nh      = (int32_t)eng->hdr.num_attn_heads;
    const int32_t fa_nkv     = (int32_t)eng->hdr.num_kv_heads;
    const int32_t fa_hd      = (int32_t)eng->hdr.attn_head_dim;
    const int32_t fa_rdim    = (int32_t)eng->hdr.rotary_dim;
    const float   rope_theta = eng->hdr.rope_theta;
    const float   fa_scale   = 1.0f / sqrtf((float)fa_hd);

    int32_t dummy_tok = 0;
    int32_t dummy_pos = 0;
    CUgraphNode prev = NULL;

    /* 0. INT4 Embed Lookup */
    {
        CUdeviceptr pi4 = eng->embed_int4.packed_i4, sc = eng->embed_int4.scales, out = eng->d_h;
        int32_t K = H;
        void *args[5] = { &pi4, &sc, &dummy_tok, &out, &K };
        CU_CHECK(graph_add_node(cu, sg->graph, NULL, 0, cu->k_int4_embed,
                                GRID_X_INT4_EMBED(K), 1u, BLOCK_X_INT4_EMBED, args, &sg->node_embed), "g_embed");
        prev = sg->node_embed;
    }

    /* 1. 32 Decoder Layers with intra-layer DAG parallelism */
    for (uint32_t lid = 0; lid < eng->hdr.num_layers; ++lid) {
        const GpuLayer *L = &eng->layers[lid];
        CUgraphNode n_rmsn = NULL, n_fwht1 = NULL, n_add1 = NULL;

        /* input_layernorm */
        {
            CUdeviceptr X = eng->d_h, W = L->input_norm, Y = eng->d_norm;
            int32_t h_arg = H; float e_arg = eps;
            void *args[5] = { &X, &W, &Y, &h_arg, &e_arg };
            CU_CHECK(graph_add_node(cu, sg->graph, &prev, 1, cu->k_rmsnorm, 1u, 1u, BLOCK_X_RMSNORM, args, &n_rmsn), "g_inorm");
        }
        /* fwht_256(d_norm -> d_xrot) */
        {
            CUdeviceptr X = eng->d_norm, Y = eng->d_xrot;
            int32_t nr = n_rows_1, K = H;
            void *args[4] = { &X, &Y, &nr, &K };
            CU_CHECK(graph_add_node(cu, sg->graph, &n_rmsn, 1, cu->k_fwht_256, GRID_X_FWHT_256(K), 1u, BLOCK_X_FWHT_256, args, &n_fwht1), "g_fwht1");
        }

        if (!L->is_full_attn) {
            CUgraphNode n_qkv = NULL, n_z = NULL, n_a = NULL, n_b = NULL;
            CUgraphNode n_conv = NULL, n_gdn = NULL, n_fwht2 = NULL, n_out = NULL;

            /* Parallel siblings: qkv, z (from d_xrot) and a, b (from d_norm) */
            {
                CUdeviceptr pw = L->lin_in_qkv.packed_w, ts = L->lin_in_qkv.tile_sel, s1 = L->lin_in_qkv.scales_s1, li = L->lin_in_qkv.ladder_idx;
                CUdeviceptr X = eng->d_xrot, Y = eng->d_buf_a;
                int32_t M = L->lin_in_qkv.M, K = L->lin_in_qkv.K;
                void *args[8] = { &pw, &ts, &s1, &li, &X, &Y, &M, &K };
                CU_CHECK(graph_add_node(cu, sg->graph, &n_fwht1, 1, cu->k_e2b_gemv, GRID_X_E2B_GEMV(M), 1u, BLOCK_X_E2B_GEMV, args, &n_qkv), "g_qkv");
            }
            {
                CUdeviceptr pw = L->lin_in_z.packed_w, ts = L->lin_in_z.tile_sel, s1 = L->lin_in_z.scales_s1, li = L->lin_in_z.ladder_idx;
                CUdeviceptr X = eng->d_xrot, Y = eng->d_buf_c;
                int32_t M = L->lin_in_z.M, K = L->lin_in_z.K;
                void *args[8] = { &pw, &ts, &s1, &li, &X, &Y, &M, &K };
                CU_CHECK(graph_add_node(cu, sg->graph, &n_fwht1, 1, cu->k_e2b_gemv, GRID_X_E2B_GEMV(M), 1u, BLOCK_X_E2B_GEMV, args, &n_z), "g_z");
            }
            {
                CUdeviceptr W = L->lin_in_a, X = eng->d_norm, Y = eng->d_a_out;
                int32_t M = lin_vh, K = H;
                void *args[5] = { &W, &X, &Y, &M, &K };
                CU_CHECK(graph_add_node(cu, sg->graph, &n_rmsn, 1, cu->k_fp16_gemv, GRID_X_FP16_GEMV(M), 1u, BLOCK_X_FP16_GEMV, args, &n_a), "g_a");
            }
            {
                CUdeviceptr W = L->lin_in_b, X = eng->d_norm, Y = eng->d_b_out;
                int32_t M = lin_vh, K = H;
                void *args[5] = { &W, &X, &Y, &M, &K };
                CU_CHECK(graph_add_node(cu, sg->graph, &n_rmsn, 1, cu->k_fp16_gemv, GRID_X_FP16_GEMV(M), 1u, BLOCK_X_FP16_GEMV, args, &n_b), "g_b");
            }
            /* conv1d_silu depends on n_qkv */
            {
                CUdeviceptr xin = eng->d_buf_a, cst = L->conv_state, cw = L->lin_conv1d, cout = eng->d_buf_b;
                int32_t C = lin_cconv, sl = conv_sl;
                void *args[6] = { &xin, &cst, &cw, &cout, &C, &sl };
                CU_CHECK(graph_add_node(cu, sg->graph, &n_qkv, 1, cu->k_conv1d_silu, GRID_X_CONV1D_SILU(C), 1u, BLOCK_X_CONV1D_SILU, args, &n_conv), "g_conv");
            }
            /* gated_delta joins {n_conv, n_z, n_a, n_b} */
            {
                CUgraphNode jdeps[4] = { n_conv, n_z, n_a, n_b };
                CUdeviceptr qkv = eng->d_buf_b, zin = eng->d_buf_c, ain = eng->d_a_out, bin = eng->d_b_out;
                CUdeviceptr alog = L->lin_alog, dtb = L->lin_dtbias, nw = L->lin_norm, st = L->ssm_state, gout = eng->d_buf_d;
                int32_t kd = lin_kd, nkh = lin_kh, nvh = lin_vh; float geps = eps;
                void *args[13] = { &qkv, &zin, &ain, &bin, &alog, &dtb, &nw, &st, &gout, &kd, &nkh, &nvh, &geps };
                CU_CHECK(graph_add_node(cu, sg->graph, jdeps, 4, cu->k_gated_delta, GRID_X_GATED_DELTA(nvh), 1u, BLOCK_X_GATED_DELTA, args, &n_gdn), "g_gdn");
            }
            /* fwht + lin_out */
            {
                CUdeviceptr X = eng->d_buf_d, Y = eng->d_xrot;
                int32_t nr = n_rows_1, K = L->lin_out.K;
                void *args[4] = { &X, &Y, &nr, &K };
                CU_CHECK(graph_add_node(cu, sg->graph, &n_gdn, 1, cu->k_fwht_256, GRID_X_FWHT_256(K), 1u, BLOCK_X_FWHT_256, args, &n_fwht2), "g_fwht_lin");
            }
            {
                CUdeviceptr pw = L->lin_out.packed_w, ts = L->lin_out.tile_sel, s1 = L->lin_out.scales_s1, li = L->lin_out.ladder_idx;
                CUdeviceptr X = eng->d_xrot, Y = eng->d_buf_e;
                int32_t M = L->lin_out.M, K = L->lin_out.K;
                void *args[8] = { &pw, &ts, &s1, &li, &X, &Y, &M, &K };
                CU_CHECK(graph_add_node(cu, sg->graph, &n_fwht2, 1, cu->k_e2b_gemv, GRID_X_E2B_GEMV(M), 1u, BLOCK_X_E2B_GEMV, args, &n_out), "g_lin_out");
            }
            /* residual add */
            {
                CUdeviceptr dst = eng->d_h, src = eng->d_buf_e; int32_t N = H;
                void *args[3] = { &dst, &src, &N };
                CU_CHECK(graph_add_node(cu, sg->graph, &n_out, 1, cu->k_add_inplace, GRID_X_ADD_INPLACE(N), 1u, BLOCK_X_ADD_INPLACE, args, &n_add1), "g_add1");
            }
        } else {
            CUgraphNode n_q = NULL, n_k = NULL, n_v = NULL;
            CUgraphNode n_prep = NULL, n_gqa = NULL, n_fwht2 = NULL, n_o = NULL;

            /* Parallel siblings: fa_q, fa_k, fa_v */
            {
                CUdeviceptr pw = L->fa_q.packed_w, ts = L->fa_q.tile_sel, s1 = L->fa_q.scales_s1, li = L->fa_q.ladder_idx;
                CUdeviceptr X = eng->d_xrot, Y = eng->d_buf_a;
                int32_t M = L->fa_q.M, K = L->fa_q.K;
                void *args[8] = { &pw, &ts, &s1, &li, &X, &Y, &M, &K };
                CU_CHECK(graph_add_node(cu, sg->graph, &n_fwht1, 1, cu->k_e2b_gemv, GRID_X_E2B_GEMV(M), 1u, BLOCK_X_E2B_GEMV, args, &n_q), "g_faq");
            }
            {
                CUdeviceptr pw = L->fa_k.packed_w, ts = L->fa_k.tile_sel, s1 = L->fa_k.scales_s1, li = L->fa_k.ladder_idx;
                CUdeviceptr X = eng->d_xrot, Y = eng->d_buf_d;
                int32_t M = L->fa_k.M, K = L->fa_k.K;
                void *args[8] = { &pw, &ts, &s1, &li, &X, &Y, &M, &K };
                CU_CHECK(graph_add_node(cu, sg->graph, &n_fwht1, 1, cu->k_e2b_gemv, GRID_X_E2B_GEMV(M), 1u, BLOCK_X_E2B_GEMV, args, &n_k), "g_fak");
            }
            {
                CUdeviceptr pw = L->fa_v.packed_w, ts = L->fa_v.tile_sel, s1 = L->fa_v.scales_s1, li = L->fa_v.ladder_idx;
                CUdeviceptr X = eng->d_xrot, Y = eng->d_buf_e;
                int32_t M = L->fa_v.M, K = L->fa_v.K;
                void *args[8] = { &pw, &ts, &s1, &li, &X, &Y, &M, &K };
                CU_CHECK(graph_add_node(cu, sg->graph, &n_fwht1, 1, cu->k_e2b_gemv, GRID_X_E2B_GEMV(M), 1u, BLOCK_X_E2B_GEMV, args, &n_v), "g_fav");
            }
            /* fa_prep joins {n_q, n_k, n_v} */
            {
                CUgraphNode qkv_deps[3] = { n_q, n_k, n_v };
                CUdeviceptr qp = eng->d_buf_a, kp = eng->d_buf_d, vp = eng->d_buf_e;
                CUdeviceptr qnw = L->fa_qnorm, knw = L->fa_knorm;
                CUdeviceptr qout = eng->d_buf_b, gout = eng->d_buf_c;
                CUdeviceptr kc = L->k_cache, vc = L->v_cache;
                int32_t p = dummy_pos, nh = fa_nh, nkv = fa_nkv, hd = fa_hd, rdim = fa_rdim;
                float rth = rope_theta, feps = eps;
                void *args[16] = { &qp, &kp, &vp, &qnw, &knw, &qout, &gout, &kc, &vc, &p, &nh, &nkv, &hd, &rdim, &rth, &feps };
                CU_CHECK(graph_add_node(cu, sg->graph, qkv_deps, 3, cu->k_fa_prep_rope_kv, GRID_X_FA_PREP(nh, nkv), 1u, BLOCK_X_FA_PREP, args, &n_prep), "g_faprep");
            }
            /* fa_gqa_gate */
            {
                CUdeviceptr qin = eng->d_buf_b, gin = eng->d_buf_c, kc = L->k_cache, vc = L->v_cache, aout = eng->d_buf_d;
                int32_t p = dummy_pos, nh = fa_nh, nkv = fa_nkv, hd = fa_hd;
                float sc = fa_scale;
                void *args[10] = { &qin, &gin, &kc, &vc, &aout, &p, &nh, &nkv, &hd, &sc };
                CU_CHECK(graph_add_node(cu, sg->graph, &n_prep, 1, cu->k_fa_gqa_gate, GRID_X_FA_GQA_GATE(nh), 1u, BLOCK_X_FA_GQA_GATE, args, &n_gqa), "g_fagqa");
            }
            if (sg->num_fa < 8) {
                sg->nodes_fa_prep[sg->num_fa] = n_prep;
                sg->nodes_fa_gqa[sg->num_fa]  = n_gqa;
                sg->fa_layer_ids[sg->num_fa]  = (int)lid;
                sg->num_fa++;
            }
            /* fwht + fa_o + add */
            {
                CUdeviceptr X = eng->d_buf_d, Y = eng->d_xrot;
                int32_t nr = n_rows_1, K = L->fa_o.K;
                void *args[4] = { &X, &Y, &nr, &K };
                CU_CHECK(graph_add_node(cu, sg->graph, &n_gqa, 1, cu->k_fwht_256, GRID_X_FWHT_256(K), 1u, BLOCK_X_FWHT_256, args, &n_fwht2), "g_fwht_fa");
            }
            {
                CUdeviceptr pw = L->fa_o.packed_w, ts = L->fa_o.tile_sel, s1 = L->fa_o.scales_s1, li = L->fa_o.ladder_idx;
                CUdeviceptr X = eng->d_xrot, Y = eng->d_buf_e;
                int32_t M = L->fa_o.M, K = L->fa_o.K;
                void *args[8] = { &pw, &ts, &s1, &li, &X, &Y, &M, &K };
                CU_CHECK(graph_add_node(cu, sg->graph, &n_fwht2, 1, cu->k_e2b_gemv, GRID_X_E2B_GEMV(M), 1u, BLOCK_X_E2B_GEMV, args, &n_o), "g_fao");
            }
            {
                CUdeviceptr dst = eng->d_h, src = eng->d_buf_e; int32_t N = H;
                void *args[3] = { &dst, &src, &N };
                CU_CHECK(graph_add_node(cu, sg->graph, &n_o, 1, cu->k_add_inplace, GRID_X_ADD_INPLACE(N), 1u, BLOCK_X_ADD_INPLACE, args, &n_add1), "g_add1_fa");
            }
        }

        /* post_attention_layernorm + parallel MLP (gate || up) -> silu_mul -> fwht -> down -> add */
        CUgraphNode n_rmsn2 = NULL, n_fwht3 = NULL, n_gate = NULL, n_up = NULL;
        CUgraphNode n_silu = NULL, n_fwht4 = NULL, n_down = NULL, n_add2 = NULL;

        {
            CUdeviceptr X = eng->d_h, W = L->post_attn_norm, Y = eng->d_norm;
            int32_t h_arg = H; float e_arg = eps;
            void *args[5] = { &X, &W, &Y, &h_arg, &e_arg };
            CU_CHECK(graph_add_node(cu, sg->graph, &n_add1, 1, cu->k_rmsnorm, 1u, 1u, BLOCK_X_RMSNORM, args, &n_rmsn2), "g_pnorm");
        }
        {
            CUdeviceptr X = eng->d_norm, Y = eng->d_xrot;
            int32_t nr = n_rows_1, K = H;
            void *args[4] = { &X, &Y, &nr, &K };
            CU_CHECK(graph_add_node(cu, sg->graph, &n_rmsn2, 1, cu->k_fwht_256, GRID_X_FWHT_256(K), 1u, BLOCK_X_FWHT_256, args, &n_fwht3), "g_fwht3");
        }
        {
            CUdeviceptr pw = L->mlp_gate.packed_w, ts = L->mlp_gate.tile_sel, s1 = L->mlp_gate.scales_s1, li = L->mlp_gate.ladder_idx;
            CUdeviceptr X = eng->d_xrot, Y = eng->d_buf_a;
            int32_t M = L->mlp_gate.M, K = L->mlp_gate.K;
            void *args[8] = { &pw, &ts, &s1, &li, &X, &Y, &M, &K };
            CU_CHECK(graph_add_node(cu, sg->graph, &n_fwht3, 1, cu->k_e2b_gemv, GRID_X_E2B_GEMV(M), 1u, BLOCK_X_E2B_GEMV, args, &n_gate), "g_gate");
        }
        {
            CUdeviceptr pw = L->mlp_up.packed_w, ts = L->mlp_up.tile_sel, s1 = L->mlp_up.scales_s1, li = L->mlp_up.ladder_idx;
            CUdeviceptr X = eng->d_xrot, Y = eng->d_buf_b;
            int32_t M = L->mlp_up.M, K = L->mlp_up.K;
            void *args[8] = { &pw, &ts, &s1, &li, &X, &Y, &M, &K };
            CU_CHECK(graph_add_node(cu, sg->graph, &n_fwht3, 1, cu->k_e2b_gemv, GRID_X_E2B_GEMV(M), 1u, BLOCK_X_E2B_GEMV, args, &n_up), "g_up");
        }
        {
            CUgraphNode gu_deps[2] = { n_gate, n_up };
            CUdeviceptr g = eng->d_buf_a, u = eng->d_buf_b, o = eng->d_buf_a; int32_t N = I;
            void *args[4] = { &g, &u, &o, &N };
            CU_CHECK(graph_add_node(cu, sg->graph, gu_deps, 2, cu->k_silu_mul, GRID_X_SILU_MUL(N), 1u, BLOCK_X_SILU_MUL, args, &n_silu), "g_silu");
        }
        {
            CUdeviceptr X = eng->d_buf_a, Y = eng->d_xrot;
            int32_t nr = n_rows_1, K = I;
            void *args[4] = { &X, &Y, &nr, &K };
            CU_CHECK(graph_add_node(cu, sg->graph, &n_silu, 1, cu->k_fwht_256, GRID_X_FWHT_256(K), 1u, BLOCK_X_FWHT_256, args, &n_fwht4), "g_fwht4");
        }
        {
            CUdeviceptr pw = L->mlp_down.packed_w, ts = L->mlp_down.tile_sel, s1 = L->mlp_down.scales_s1, li = L->mlp_down.ladder_idx;
            CUdeviceptr X = eng->d_xrot, Y = eng->d_buf_e;
            int32_t M = L->mlp_down.M, K = L->mlp_down.K;
            void *args[8] = { &pw, &ts, &s1, &li, &X, &Y, &M, &K };
            CU_CHECK(graph_add_node(cu, sg->graph, &n_fwht4, 1, cu->k_e2b_gemv, GRID_X_E2B_GEMV(M), 1u, BLOCK_X_E2B_GEMV, args, &n_down), "g_down");
        }
        {
            CUdeviceptr dst = eng->d_h, src = eng->d_buf_e; int32_t N = H;
            void *args[3] = { &dst, &src, &N };
            CU_CHECK(graph_add_node(cu, sg->graph, &n_down, 1, cu->k_add_inplace, GRID_X_ADD_INPLACE(N), 1u, BLOCK_X_ADD_INPLACE, args, &n_add2), "g_add2");
        }
        prev = n_add2;
    }

    /* 2. Optional Final RMSNorm + INT4 Tied LM Head + GPU Argmax */
    if (with_logits) {
        CUgraphNode n_fnorm = NULL, n_lm = NULL, n_argm = NULL;
        {
            CUdeviceptr X = eng->d_h, W = eng->final_norm, Y = eng->d_norm;
            int32_t h_arg = H; float e_arg = eps;
            void *args[5] = { &X, &W, &Y, &h_arg, &e_arg };
            CU_CHECK(graph_add_node(cu, sg->graph, &prev, 1, cu->k_rmsnorm, 1u, 1u, BLOCK_X_RMSNORM, args, &n_fnorm), "g_fnorm");
        }
        {
            CUdeviceptr pi4 = eng->embed_int4.packed_i4, sc = eng->embed_int4.scales;
            CUdeviceptr X = eng->d_norm, Y = eng->d_logits;
            int32_t M = V, K = H;
            void *args[6] = { &pi4, &sc, &X, &Y, &M, &K };
            CU_CHECK(graph_add_node(cu, sg->graph, &n_fnorm, 1, cu->k_int4_gemv, GRID_X_INT4_GEMV(M), 1u, BLOCK_X_INT4_GEMV, args, &n_lm), "g_lmhead");
        }
        {
            CUdeviceptr logits = eng->d_logits, oidx = eng->d_argmax_idx, omax = 0;
            int32_t v_arg = V;
            void *args[4] = { &logits, &oidx, &omax, &v_arg };
            CU_CHECK(graph_add_node(cu, sg->graph, &n_lm, 1, cu->k_argmax_f16, GRID_X_ARGMAX_F16, 1u, BLOCK_X_ARGMAX_F16, args, &n_argm), "g_argmax");
        }
    }

    CU_CHECK(cu->cuGraphInstantiateWithFlags(&sg->exec, sg->graph, 0ULL), "cuGraphInstantiateWithFlags");
    sg->ready = 1;
    return 0;
}

static void step_graph_destroy(CudaDriver *cu, StepGraph *sg) {
    if (!sg || !cu) return;
    if (sg->exec && cu->cuGraphExecDestroy) cu->cuGraphExecDestroy(sg->exec);
    if (sg->graph && cu->cuGraphDestroy)    cu->cuGraphDestroy(sg->graph);
    memset(sg, 0, sizeof(*sg));
}

static int engine_launch_step_graph(VidaEngine *eng, StepGraph *sg, int32_t tok_id, int32_t pos) {
    CudaDriver *cu = &eng->cu;
    const int32_t H          = (int32_t)eng->hdr.hidden_size;
    const float   eps        = eng->hdr.rms_eps;
    const int32_t fa_nh      = (int32_t)eng->hdr.num_attn_heads;
    const int32_t fa_nkv     = (int32_t)eng->hdr.num_kv_heads;
    const int32_t fa_hd      = (int32_t)eng->hdr.attn_head_dim;
    const int32_t fa_rdim    = (int32_t)eng->hdr.rotary_dim;
    const float   rope_theta = eng->hdr.rope_theta;
    const float   fa_scale   = 1.0f / sqrtf((float)fa_hd);

    /* Update 1 embed node (tok_id) */
    {
        CUdeviceptr pi4 = eng->embed_int4.packed_i4, sc = eng->embed_int4.scales, out = eng->d_h;
        int32_t K = H;
        void *args[5] = { &pi4, &sc, &tok_id, &out, &K };
        CUDA_KERNEL_NODE_PARAMS_V1 p = {
            cu->k_int4_embed, GRID_X_INT4_EMBED(K), 1u, 1u, BLOCK_X_INT4_EMBED, 1u, 1u, 0u, args, NULL
        };
        CU_CHECK(cu->cuGraphExecKernelNodeSetParams(sg->exec, sg->node_embed, &p), "upd_embed");
    }

    /* Update 8 FullAttention layer pairs (pos) */
    for (int i = 0; i < sg->num_fa; ++i) {
        const GpuLayer *L = &eng->layers[sg->fa_layer_ids[i]];
        {
            CUdeviceptr qp = eng->d_buf_a, kp = eng->d_buf_d, vp = eng->d_buf_e;
            CUdeviceptr qnw = L->fa_qnorm, knw = L->fa_knorm;
            CUdeviceptr qout = eng->d_buf_b, gout = eng->d_buf_c;
            CUdeviceptr kc = L->k_cache, vc = L->v_cache;
            int32_t p_arg = pos, nh = fa_nh, nkv = fa_nkv, hd = fa_hd, rdim = fa_rdim;
            float rth = rope_theta, feps = eps;
            void *args[16] = { &qp, &kp, &vp, &qnw, &knw, &qout, &gout, &kc, &vc, &p_arg, &nh, &nkv, &hd, &rdim, &rth, &feps };
            CUDA_KERNEL_NODE_PARAMS_V1 p = {
                cu->k_fa_prep_rope_kv, GRID_X_FA_PREP(nh, nkv), 1u, 1u, BLOCK_X_FA_PREP, 1u, 1u, 0u, args, NULL
            };
            CU_CHECK(cu->cuGraphExecKernelNodeSetParams(sg->exec, sg->nodes_fa_prep[i], &p), "upd_faprep");
        }
        {
            CUdeviceptr qin = eng->d_buf_b, gin = eng->d_buf_c, kc = L->k_cache, vc = L->v_cache, aout = eng->d_buf_d;
            int32_t p_arg = pos, nh = fa_nh, nkv = fa_nkv, hd = fa_hd;
            float sc = fa_scale;
            void *args[10] = { &qin, &gin, &kc, &vc, &aout, &p_arg, &nh, &nkv, &hd, &sc };
            CUDA_KERNEL_NODE_PARAMS_V1 p = {
                cu->k_fa_gqa_gate, GRID_X_FA_GQA_GATE(nh), 1u, 1u, BLOCK_X_FA_GQA_GATE, 1u, 1u, 0u, args, NULL
            };
            CU_CHECK(cu->cuGraphExecKernelNodeSetParams(sg->exec, sg->nodes_fa_gqa[i], &p), "upd_fagqa");
        }
    }

    CU_CHECK(cu->cuGraphLaunch(sg->exec, cu->stream), "cuGraphLaunch");
    return 0;
}

/* ============================================================================
 * 5. Engine Load / Free / Reset
 * ============================================================================ */

static int engine_load_vidac(VidaEngine *eng, const char *vidac_path, const char *cubin_path, int max_seq) {
    memset(eng, 0, sizeof(*eng));
    eng->max_seq = max_seq;

    double t_all0 = now_ms();

    if (cuda_driver_init(&eng->cu, cubin_path, 2200u) != 0) {
        return -1;
    }

    size_t free_b0 = 0, total_b = 0;
    eng->cu.cuMemGetInfo(&free_b0, &total_b);
    eng->vram_free_before_mib = free_b0 / (1024u * 1024u);
    eng->vram_total_mib       = total_b / (1024u * 1024u);

    /* Win32 mmap of .vidac */
    double t_map0 = now_ms();
    HANDLE hFile = CreateFileA(vidac_path, GENERIC_READ, FILE_SHARE_READ, NULL,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (hFile == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "[vidac] ERROR: cannot open %s (Win32 err=%lu)\n", vidac_path, GetLastError());
        return -1;
    }
    LARGE_INTEGER fsz_li;
    if (!GetFileSizeEx(hFile, &fsz_li) || fsz_li.QuadPart < (LONGLONG)sizeof(VidacHeader)) {
        fprintf(stderr, "[vidac] ERROR: invalid file size on %s\n", vidac_path);
        CloseHandle(hFile);
        return -1;
    }
    uint64_t fsz = (uint64_t)fsz_li.QuadPart;

    HANDLE hMap = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMap) {
        fprintf(stderr, "[vidac] ERROR: CreateFileMappingA failed (%lu)\n", GetLastError());
        CloseHandle(hFile);
        return -1;
    }
    const uint8_t *base = (const uint8_t *)MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!base) {
        fprintf(stderr, "[vidac] ERROR: MapViewOfFile failed (%lu)\n", GetLastError());
        CloseHandle(hMap);
        CloseHandle(hFile);
        return -1;
    }
    eng->mmap_ms = now_ms() - t_map0;

    memcpy(&eng->hdr, base, sizeof(VidacHeader));
    if (eng->hdr.magic != VIDAC_MAGIC || eng->hdr.version != VIDAC_VERSION) {
        fprintf(stderr, "[vidac] ERROR: bad magic=0x%08X version=%u\n", eng->hdr.magic, eng->hdr.version);
        UnmapViewOfFile(base); CloseHandle(hMap); CloseHandle(hFile);
        return -1;
    }
    if (eng->hdr.total_file_bytes != fsz || eng->hdr.data_offset >= fsz) {
        fprintf(stderr, "[vidac] ERROR: file size mismatch (%llu vs %llu)\n",
                (unsigned long long)fsz, (unsigned long long)eng->hdr.total_file_bytes);
        UnmapViewOfFile(base); CloseHandle(hMap); CloseHandle(hFile);
        return -1;
    }

    /* Bulk H2D upload of contiguous 64-byte-aligned payload region */
    double t_h2d0 = now_ms();
    eng->weights_bytes = (size_t)(eng->hdr.total_file_bytes - eng->hdr.data_offset);
    if (eng->cu.cuMemAlloc(&eng->d_weights_base, eng->weights_bytes) != CUDA_SUCCESS) {
        fprintf(stderr, "[vidac] ERROR: cuMemAlloc(%zu bytes) failed for weights\n", eng->weights_bytes);
        UnmapViewOfFile(base); CloseHandle(hMap); CloseHandle(hFile);
        return -1;
    }

    const size_t chunk_sz = 64u * 1024u * 1024u;
    size_t uploaded = 0;
    const uint8_t *src_payload = base + eng->hdr.data_offset;
    while (uploaded < eng->weights_bytes) {
        size_t n = eng->weights_bytes - uploaded;
        if (n > chunk_sz) n = chunk_sz;
        if (eng->cu.cuMemcpyHtoD(eng->d_weights_base + uploaded, src_payload + uploaded, n) != CUDA_SUCCESS) {
            fprintf(stderr, "[vidac] ERROR: cuMemcpyHtoD failed at offset %zu\n", uploaded);
            UnmapViewOfFile(base); CloseHandle(hMap); CloseHandle(hFile);
            return -1;
        }
        uploaded += n;
    }
    eng->cu.cuCtxSynchronize();
    eng->h2d_ms = now_ms() - t_h2d0;

    /* Bind all tensor descriptors to device pointers */
    const VidacTensorDesc *descs = (const VidacTensorDesc *)(base + eng->hdr.desc_offset);
    for (uint32_t lid = 0; lid < eng->hdr.num_layers; ++lid) {
        eng->layers[lid].is_full_attn = (int)eng->hdr.layer_is_full_attn[lid];
    }

    for (uint32_t i = 0; i < eng->hdr.num_tensors; ++i) {
        const VidacTensorDesc *d = &descs[i];
        CUdeviceptr p0 = (d->sz[0] > 0) ? (eng->d_weights_base + (d->off[0] - eng->hdr.data_offset)) : 0;
        CUdeviceptr p1 = (d->sz[1] > 0) ? (eng->d_weights_base + (d->off[1] - eng->hdr.data_offset)) : 0;
        CUdeviceptr p2 = (d->sz[2] > 0) ? (eng->d_weights_base + (d->off[2] - eng->hdr.data_offset)) : 0;
        CUdeviceptr p3 = (d->sz[3] > 0) ? (eng->d_weights_base + (d->off[3] - eng->hdr.data_offset)) : 0;

        if (d->layer_idx < 0) {
            if (d->role_id == ROLE_EMBED_INT4) {
                eng->embed_int4.packed_i4 = p0;
                eng->embed_int4.scales    = p1;
                eng->embed_int4.M         = (int32_t)d->M;
                eng->embed_int4.K         = (int32_t)d->K;
            } else if (d->role_id == ROLE_FINAL_NORM) {
                eng->final_norm = p0;
            }
            continue;
        }

        if ((uint32_t)d->layer_idx >= eng->hdr.num_layers) continue;
        GpuLayer *L = &eng->layers[d->layer_idx];

#define BIND_E2B(dst) do { \
    (dst).packed_w   = p0; \
    (dst).tile_sel   = p1; \
    (dst).scales_s1  = p2; \
    (dst).ladder_idx = p3; \
    (dst).M          = (int32_t)d->M; \
    (dst).K          = (int32_t)d->K; \
} while (0)

        switch (d->role_id) {
            case ROLE_INPUT_NORM:     L->input_norm     = p0; break;
            case ROLE_POST_ATTN_NORM: L->post_attn_norm = p0; break;
            case ROLE_MLP_GATE:       BIND_E2B(L->mlp_gate);  break;
            case ROLE_MLP_UP:         BIND_E2B(L->mlp_up);    break;
            case ROLE_MLP_DOWN:       BIND_E2B(L->mlp_down);  break;
            case ROLE_LIN_IN_QKV:     BIND_E2B(L->lin_in_qkv); break;
            case ROLE_LIN_IN_Z:       BIND_E2B(L->lin_in_z);   break;
            case ROLE_LIN_IN_A:       L->lin_in_a       = p0; break;
            case ROLE_LIN_IN_B:       L->lin_in_b       = p0; break;
            case ROLE_LIN_CONV1D:     L->lin_conv1d     = p0; break;
            case ROLE_LIN_ALOG:       L->lin_alog       = p0; break;
            case ROLE_LIN_DTBIAS:     L->lin_dtbias     = p0; break;
            case ROLE_LIN_NORM:       L->lin_norm       = p0; break;
            case ROLE_LIN_OUT:        BIND_E2B(L->lin_out);   break;
            case ROLE_FA_Q:           BIND_E2B(L->fa_q);      break;
            case ROLE_FA_K:           BIND_E2B(L->fa_k);      break;
            case ROLE_FA_V:           BIND_E2B(L->fa_v);      break;
            case ROLE_FA_O:           BIND_E2B(L->fa_o);      break;
            case ROLE_FA_QNORM:       L->fa_qnorm       = p0; break;
            case ROLE_FA_KNORM:       L->fa_knorm       = p0; break;
            default: break;
        }
#undef BIND_E2B
    }

    UnmapViewOfFile(base);
    CloseHandle(hMap);
    CloseHandle(hFile);

    /* Allocate GatedDeltaNet state pool & FullAttn KV cache pool */
    uint32_t n_lin = 0, n_fa = 0;
    for (uint32_t lid = 0; lid < eng->hdr.num_layers; ++lid) {
        if (eng->layers[lid].is_full_attn) n_fa++; else n_lin++;
    }

    size_t conv_c = (size_t)(eng->hdr.lin_k_heads * 2 + eng->hdr.lin_v_heads) * eng->hdr.lin_head_dim;
    size_t conv_bytes_per_layer = conv_c * eng->hdr.conv_kernel * sizeof(uint16_t);
    size_t ssm_bytes_per_layer  = (size_t)eng->hdr.lin_v_heads * eng->hdr.lin_head_dim * eng->hdr.lin_head_dim * sizeof(float);
    eng->gdn_state_pool_bytes = (size_t)n_lin * (conv_bytes_per_layer + ssm_bytes_per_layer);

    size_t kv_bytes_per_layer = (size_t)eng->max_seq * eng->hdr.num_kv_heads * eng->hdr.attn_head_dim * sizeof(uint16_t);
    eng->kv_cache_pool_bytes  = (size_t)n_fa * 2u * kv_bytes_per_layer;

    CU_CHECK(eng->cu.cuMemAlloc(&eng->d_gdn_state_pool, eng->gdn_state_pool_bytes), "cuMemAlloc gdn_state");
    CU_CHECK(eng->cu.cuMemAlloc(&eng->d_kv_cache_pool,  eng->kv_cache_pool_bytes),  "cuMemAlloc kv_cache");
    CU_CHECK(eng->cu.cuMemsetD8(eng->d_gdn_state_pool, 0, eng->gdn_state_pool_bytes), "cuMemsetD8 gdn");
    CU_CHECK(eng->cu.cuMemsetD8(eng->d_kv_cache_pool,  0, eng->kv_cache_pool_bytes),  "cuMemsetD8 kv");

    size_t gdn_off = 0, kv_off = 0;
    for (uint32_t lid = 0; lid < eng->hdr.num_layers; ++lid) {
        GpuLayer *L = &eng->layers[lid];
        if (L->is_full_attn) {
            L->k_cache = eng->d_kv_cache_pool + kv_off; kv_off += kv_bytes_per_layer;
            L->v_cache = eng->d_kv_cache_pool + kv_off; kv_off += kv_bytes_per_layer;
        } else {
            L->conv_state = eng->d_gdn_state_pool + gdn_off; gdn_off += conv_bytes_per_layer;
            L->ssm_state  = eng->d_gdn_state_pool + gdn_off; gdn_off += ssm_bytes_per_layer;
        }
    }

    /* Allocate B=1 scratch workspace in one 256B-aligned pool */
    size_t sc_off = 0;
#define ALIGN256(x) (((x) + 255u) & ~(size_t)255u)
    size_t off_h       = sc_off; sc_off += ALIGN256((size_t)eng->hdr.hidden_size * 2u);
    size_t off_norm    = sc_off; sc_off += ALIGN256((size_t)eng->hdr.hidden_size * 2u);
    size_t off_xrot    = sc_off; sc_off += ALIGN256((size_t)eng->hdr.intermediate_size * 2u);
    size_t off_buf_a   = sc_off; sc_off += ALIGN256((size_t)eng->hdr.intermediate_size * 2u);
    size_t off_buf_b   = sc_off; sc_off += ALIGN256((size_t)eng->hdr.intermediate_size * 2u);
    size_t off_buf_c   = sc_off; sc_off += ALIGN256(4096u * 2u);
    size_t off_buf_d   = sc_off; sc_off += ALIGN256(4096u * 2u);
    size_t off_buf_e   = sc_off; sc_off += ALIGN256((size_t)eng->hdr.hidden_size * 2u);
    size_t off_a_out   = sc_off; sc_off += ALIGN256(64u * 2u);
    size_t off_b_out   = sc_off; sc_off += ALIGN256(64u * 2u);
    size_t off_logits  = sc_off; sc_off += ALIGN256((size_t)eng->hdr.vocab_size * 2u);
    size_t off_argmax  = sc_off; sc_off += ALIGN256(16u);
#undef ALIGN256

    eng->scratch_pool_bytes = sc_off;
    CU_CHECK(eng->cu.cuMemAlloc(&eng->d_scratch_pool, sc_off), "cuMemAlloc scratch");
    eng->d_h          = eng->d_scratch_pool + off_h;
    eng->d_norm       = eng->d_scratch_pool + off_norm;
    eng->d_xrot       = eng->d_scratch_pool + off_xrot;
    eng->d_buf_a      = eng->d_scratch_pool + off_buf_a;
    eng->d_buf_b      = eng->d_scratch_pool + off_buf_b;
    eng->d_buf_c      = eng->d_scratch_pool + off_buf_c;
    eng->d_buf_d      = eng->d_scratch_pool + off_buf_d;
    eng->d_buf_e      = eng->d_scratch_pool + off_buf_e;
    eng->d_a_out      = eng->d_scratch_pool + off_a_out;
    eng->d_b_out      = eng->d_scratch_pool + off_b_out;
    eng->d_logits     = eng->d_scratch_pool + off_logits;
    eng->d_argmax_idx = eng->d_scratch_pool + off_argmax;

    eng->h_logits_f16 = (uint16_t *)malloc((size_t)eng->hdr.vocab_size * sizeof(uint16_t));
    eng->h_logits_f32 = (float    *)malloc((size_t)eng->hdr.vocab_size * sizeof(float));
    if (!eng->h_logits_f16 || !eng->h_logits_f32) return -1;
    if (eng->cu.cuMemHostAlloc) {
        if (eng->cu.cuMemHostAlloc((void **)&eng->h_argmax_pinned, 64u, 0u) != CUDA_SUCCESS) {
            eng->h_argmax_pinned = NULL;
        }
    }

    /* Build CUDA Graphs (eliminates 572 WDDM kernel launch overheads per token!) */
    double t_gr0 = now_ms();
    if (eng->cu.has_graphs) {
        if (engine_build_step_graph(eng, &eng->g_decode,  1) != 0 ||
            engine_build_step_graph(eng, &eng->g_prefill, 0) != 0) {
            fprintf(stderr, "[cuda] WARNING: CUDA Graph build failed, falling back to direct launches\n");
            step_graph_destroy(&eng->cu, &eng->g_decode);
            step_graph_destroy(&eng->cu, &eng->g_prefill);
        }
    }
    eng->graph_build_ms = now_ms() - t_gr0;

    eng->cu.cuCtxSynchronize();
    eng->total_load_ms = now_ms() - t_all0;

    size_t free_b1 = 0;
    eng->cu.cuMemGetInfo(&free_b1, &total_b);
    eng->vram_free_after_mib  = free_b1 / (1024u * 1024u);
    eng->vram_system_used_mib = (total_b - free_b1) / (1024u * 1024u);
    eng->vram_delta_mib       = (free_b0 > free_b1) ? ((free_b0 - free_b1) / (1024u * 1024u)) : 0u;
    eng->vram_allocated_mib   = (eng->weights_bytes + eng->gdn_state_pool_bytes +
                                 eng->kv_cache_pool_bytes + eng->scratch_pool_bytes) / (1024u * 1024u);
    return 0;
}

static void engine_free(VidaEngine *eng) {
    if (!eng) return;
    step_graph_destroy(&eng->cu, &eng->g_decode);
    step_graph_destroy(&eng->cu, &eng->g_prefill);
    if (eng->cu.cuMemFree) {
        if (eng->d_scratch_pool)   eng->cu.cuMemFree(eng->d_scratch_pool);
        if (eng->d_kv_cache_pool)  eng->cu.cuMemFree(eng->d_kv_cache_pool);
        if (eng->d_gdn_state_pool) eng->cu.cuMemFree(eng->d_gdn_state_pool);
        if (eng->d_weights_base)   eng->cu.cuMemFree(eng->d_weights_base);
    }
    if (eng->h_argmax_pinned && eng->cu.cuMemFreeHost) {
        eng->cu.cuMemFreeHost(eng->h_argmax_pinned);
    }
    free(eng->h_logits_f16);
    free(eng->h_logits_f32);
    cuda_driver_shutdown(&eng->cu);
    memset(eng, 0, sizeof(*eng));
}

static int engine_reset_state(VidaEngine *eng) {
    if (eng->cu.stream && eng->cu.cuStreamSynchronize) {
        eng->cu.cuStreamSynchronize(eng->cu.stream);
    }
    CU_CHECK(eng->cu.cuMemsetD8(eng->d_gdn_state_pool, 0, eng->gdn_state_pool_bytes), "reset gdn_state");
    return 0;
}

/* ============================================================================
 * 6. Direct Launch Fallback & Unified forward_token_gpu()
 * ============================================================================ */

static inline int launch_fwht(CudaDriver *cu, CUdeviceptr X, CUdeviceptr Y, int32_t K) {
    int32_t n_rows = 1;
    void *args[4] = { &X, &Y, &n_rows, &K };
    return cu->cuLaunchKernel(cu->k_fwht_256, GRID_X_FWHT_256(K), 1u, 1u, BLOCK_X_FWHT_256, 1u, 1u, 0, cu->stream, args, NULL);
}

static inline int launch_e2b(CudaDriver *cu, const GpuE2bMatrix *W, CUdeviceptr X_rot, CUdeviceptr Y) {
    CUdeviceptr pw = W->packed_w, ts = W->tile_sel, s1 = W->scales_s1, li = W->ladder_idx;
    int32_t M = W->M, K = W->K;
    void *args[8] = { &pw, &ts, &s1, &li, &X_rot, &Y, &M, &K };
    return cu->cuLaunchKernel(cu->k_e2b_gemv, GRID_X_E2B_GEMV(M), 1u, 1u, BLOCK_X_E2B_GEMV, 1u, 1u, 0, cu->stream, args, NULL);
}

static inline int launch_rmsnorm(CudaDriver *cu, CUdeviceptr X, CUdeviceptr W, CUdeviceptr Y, int32_t H, float eps) {
    void *args[5] = { &X, &W, &Y, &H, &eps };
    return cu->cuLaunchKernel(cu->k_rmsnorm, 1u, 1u, 1u, BLOCK_X_RMSNORM, 1u, 1u, 0, cu->stream, args, NULL);
}

static inline int launch_add_inplace(CudaDriver *cu, CUdeviceptr dst, CUdeviceptr src, int32_t N) {
    void *args[3] = { &dst, &src, &N };
    return cu->cuLaunchKernel(cu->k_add_inplace, GRID_X_ADD_INPLACE(N), 1u, 1u, BLOCK_X_ADD_INPLACE, 1u, 1u, 0, cu->stream, args, NULL);
}

static int forward_token_gpu(VidaEngine *eng, int32_t tok_id, int32_t pos, int need_logits) {
    if (pos < 0 || pos >= eng->max_seq) {
        fprintf(stderr, "[engine] ERROR: pos=%d exceeds max_seq=%d\n", pos, eng->max_seq);
        return -1;
    }

    /* Fast path: single CUDA Graph launch (1 WDDM submit for all 572 kernels!) */
    if (need_logits && eng->g_decode.ready) {
        return engine_launch_step_graph(eng, &eng->g_decode, tok_id, pos);
    }
    if (!need_logits && eng->g_prefill.ready) {
        return engine_launch_step_graph(eng, &eng->g_prefill, tok_id, pos);
    }

    /* Direct fallback if CUDA Graphs unavailable */
    CudaDriver *cu = &eng->cu;
    const int32_t H    = (int32_t)eng->hdr.hidden_size;
    const int32_t I    = (int32_t)eng->hdr.intermediate_size;
    const int32_t V    = (int32_t)eng->hdr.vocab_size;
    const float   eps  = eng->hdr.rms_eps;

    {
        CUdeviceptr pi4 = eng->embed_int4.packed_i4, sc = eng->embed_int4.scales, out = eng->d_h;
        int32_t K = H;
        void *args[5] = { &pi4, &sc, &tok_id, &out, &K };
        CU_CHECK(cu->cuLaunchKernel(cu->k_int4_embed, GRID_X_INT4_EMBED(K), 1u, 1u, BLOCK_X_INT4_EMBED, 1u, 1u, 0, cu->stream, args, NULL), "int4_embed");
    }

    const int32_t lin_key_dim = (int32_t)(eng->hdr.lin_k_heads * eng->hdr.lin_head_dim);
    const int32_t lin_c_conv  = (int32_t)((eng->hdr.lin_k_heads * 2u + eng->hdr.lin_v_heads) * eng->hdr.lin_head_dim);
    const int32_t lin_k_heads = (int32_t)eng->hdr.lin_k_heads;
    const int32_t lin_v_heads = (int32_t)eng->hdr.lin_v_heads;
    const int32_t conv_slen   = (int32_t)eng->hdr.conv_kernel;
    const int32_t fa_nh       = (int32_t)eng->hdr.num_attn_heads;
    const int32_t fa_nkv      = (int32_t)eng->hdr.num_kv_heads;
    const int32_t fa_hd       = (int32_t)eng->hdr.attn_head_dim;
    const int32_t fa_rdim     = (int32_t)eng->hdr.rotary_dim;
    const float   rope_theta  = eng->hdr.rope_theta;
    const float   fa_scale    = 1.0f / sqrtf((float)fa_hd);

    for (uint32_t lid = 0; lid < eng->hdr.num_layers; ++lid) {
        const GpuLayer *L = &eng->layers[lid];
        CU_CHECK(launch_rmsnorm(cu, eng->d_h, L->input_norm, eng->d_norm, H, eps), "input_rmsnorm");
        CU_CHECK(launch_fwht(cu, eng->d_norm, eng->d_xrot, H), "fwht_attn_in");

        if (!L->is_full_attn) {
            CU_CHECK(launch_e2b(cu, &L->lin_in_qkv, eng->d_xrot, eng->d_buf_a), "lin_in_qkv");
            CU_CHECK(launch_e2b(cu, &L->lin_in_z,   eng->d_xrot, eng->d_buf_c), "lin_in_z");
            {
                CUdeviceptr Wa = L->lin_in_a, X = eng->d_norm, Ya = eng->d_a_out;
                int32_t M = lin_v_heads, K = H;
                void *args[5] = { &Wa, &X, &Ya, &M, &K };
                CU_CHECK(cu->cuLaunchKernel(cu->k_fp16_gemv, GRID_X_FP16_GEMV(M), 1u, 1u, BLOCK_X_FP16_GEMV, 1u, 1u, 0, cu->stream, args, NULL), "lin_in_a");
            }
            {
                CUdeviceptr Wb = L->lin_in_b, X = eng->d_norm, Yb = eng->d_b_out;
                int32_t M = lin_v_heads, K = H;
                void *args[5] = { &Wb, &X, &Yb, &M, &K };
                CU_CHECK(cu->cuLaunchKernel(cu->k_fp16_gemv, GRID_X_FP16_GEMV(M), 1u, 1u, BLOCK_X_FP16_GEMV, 1u, 1u, 0, cu->stream, args, NULL), "lin_in_b");
            }
            {
                CUdeviceptr xin = eng->d_buf_a, cst = L->conv_state, cw = L->lin_conv1d, cout = eng->d_buf_b;
                int32_t C = lin_c_conv, sl = conv_slen;
                void *args[6] = { &xin, &cst, &cw, &cout, &C, &sl };
                CU_CHECK(cu->cuLaunchKernel(cu->k_conv1d_silu, GRID_X_CONV1D_SILU(C), 1u, 1u, BLOCK_X_CONV1D_SILU, 1u, 1u, 0, cu->stream, args, NULL), "conv1d_silu");
            }
            {
                CUdeviceptr qkv = eng->d_buf_b, zin = eng->d_buf_c, ain = eng->d_a_out, bin = eng->d_b_out;
                CUdeviceptr alog = L->lin_alog, dtb = L->lin_dtbias, nw = L->lin_norm, st = L->ssm_state, gout = eng->d_buf_d;
                int32_t kd = lin_key_dim, nkh = lin_k_heads, nvh = lin_v_heads; float geps = eps;
                void *args[13] = { &qkv, &zin, &ain, &bin, &alog, &dtb, &nw, &st, &gout, &kd, &nkh, &nvh, &geps };
                CU_CHECK(cu->cuLaunchKernel(cu->k_gated_delta, GRID_X_GATED_DELTA(nvh), 1u, 1u, BLOCK_X_GATED_DELTA, 1u, 1u, 0, cu->stream, args, NULL), "gated_delta");
            }
            CU_CHECK(launch_fwht(cu, eng->d_buf_d, eng->d_xrot, L->lin_out.K), "fwht_lin_out");
            CU_CHECK(launch_e2b(cu, &L->lin_out, eng->d_xrot, eng->d_buf_e), "lin_out");
        } else {
            CU_CHECK(launch_e2b(cu, &L->fa_q, eng->d_xrot, eng->d_buf_a), "fa_q");
            CU_CHECK(launch_e2b(cu, &L->fa_k, eng->d_xrot, eng->d_buf_d), "fa_k");
            CU_CHECK(launch_e2b(cu, &L->fa_v, eng->d_xrot, eng->d_buf_e), "fa_v");
            {
                CUdeviceptr qp = eng->d_buf_a, kp = eng->d_buf_d, vp = eng->d_buf_e;
                CUdeviceptr qnw = L->fa_qnorm, knw = L->fa_knorm;
                CUdeviceptr qout = eng->d_buf_b, gout = eng->d_buf_c, kc = L->k_cache, vc = L->v_cache;
                int32_t p = pos, nh = fa_nh, nkv = fa_nkv, hd = fa_hd, rdim = fa_rdim;
                float rth = rope_theta, feps = eps;
                void *args[16] = { &qp, &kp, &vp, &qnw, &knw, &qout, &gout, &kc, &vc, &p, &nh, &nkv, &hd, &rdim, &rth, &feps };
                CU_CHECK(cu->cuLaunchKernel(cu->k_fa_prep_rope_kv, GRID_X_FA_PREP(nh, nkv), 1u, 1u, BLOCK_X_FA_PREP, 1u, 1u, 0, cu->stream, args, NULL), "fa_prep_rope_kv");
            }
            {
                CUdeviceptr qin = eng->d_buf_b, gin = eng->d_buf_c, kc = L->k_cache, vc = L->v_cache, aout = eng->d_buf_d;
                int32_t p = pos, nh = fa_nh, nkv = fa_nkv, hd = fa_hd; float sc = fa_scale;
                void *args[10] = { &qin, &gin, &kc, &vc, &aout, &p, &nh, &nkv, &hd, &sc };
                CU_CHECK(cu->cuLaunchKernel(cu->k_fa_gqa_gate, GRID_X_FA_GQA_GATE(nh), 1u, 1u, BLOCK_X_FA_GQA_GATE, 1u, 1u, 0, cu->stream, args, NULL), "fa_gqa_gate");
            }
            CU_CHECK(launch_fwht(cu, eng->d_buf_d, eng->d_xrot, L->fa_o.K), "fwht_fa_o");
            CU_CHECK(launch_e2b(cu, &L->fa_o, eng->d_xrot, eng->d_buf_e), "fa_o");
        }

        CU_CHECK(launch_add_inplace(cu, eng->d_h, eng->d_buf_e, H), "add_attn");
        CU_CHECK(launch_rmsnorm(cu, eng->d_h, L->post_attn_norm, eng->d_norm, H, eps), "post_attn_rmsnorm");
        CU_CHECK(launch_fwht(cu, eng->d_norm, eng->d_xrot, H), "fwht_mlp_in");
        CU_CHECK(launch_e2b(cu, &L->mlp_gate, eng->d_xrot, eng->d_buf_a), "mlp_gate");
        CU_CHECK(launch_e2b(cu, &L->mlp_up,   eng->d_xrot, eng->d_buf_b), "mlp_up");
        {
            CUdeviceptr g = eng->d_buf_a, u = eng->d_buf_b, o = eng->d_buf_a; int32_t N = I;
            void *args[4] = { &g, &u, &o, &N };
            CU_CHECK(cu->cuLaunchKernel(cu->k_silu_mul, GRID_X_SILU_MUL(N), 1u, 1u, BLOCK_X_SILU_MUL, 1u, 1u, 0, cu->stream, args, NULL), "silu_mul");
        }
        CU_CHECK(launch_fwht(cu, eng->d_buf_a, eng->d_xrot, I), "fwht_mlp_down");
        CU_CHECK(launch_e2b(cu, &L->mlp_down, eng->d_xrot, eng->d_buf_e), "mlp_down");
        CU_CHECK(launch_add_inplace(cu, eng->d_h, eng->d_buf_e, H), "add_mlp");
    }

    if (need_logits) {
        CU_CHECK(launch_rmsnorm(cu, eng->d_h, eng->final_norm, eng->d_norm, H, eps), "final_rmsnorm");
        {
            CUdeviceptr pi4 = eng->embed_int4.packed_i4, sc = eng->embed_int4.scales;
            CUdeviceptr X = eng->d_norm, Y = eng->d_logits;
            int32_t M = V, K = H;
            void *args[6] = { &pi4, &sc, &X, &Y, &M, &K };
            CU_CHECK(cu->cuLaunchKernel(cu->k_int4_gemv, GRID_X_INT4_GEMV(M), 1u, 1u, BLOCK_X_INT4_GEMV, 1u, 1u, 0, cu->stream, args, NULL), "lm_head_int4");
        }
        {
            CUdeviceptr logits = eng->d_logits, oidx = eng->d_argmax_idx, omax = 0; int32_t v_arg = V;
            void *args[4] = { &logits, &oidx, &omax, &v_arg };
            CU_CHECK(cu->cuLaunchKernel(cu->k_argmax_f16, GRID_X_ARGMAX_F16, 1u, 1u, BLOCK_X_ARGMAX_F16, 1u, 1u, 0, cu->stream, args, NULL), "argmax_f16");
        }
    }

    return 0;
}

static int32_t gpu_read_argmax_idx(VidaEngine *eng) {
    if (eng->h_argmax_pinned && eng->cu.cuMemcpyDtoHAsync && eng->cu.stream && eng->cu.cuStreamSynchronize) {
        if (eng->cu.cuMemcpyDtoHAsync(eng->h_argmax_pinned, eng->d_argmax_idx, sizeof(int32_t), eng->cu.stream) != CUDA_SUCCESS) {
            return -1;
        }
        if (eng->cu.cuStreamSynchronize(eng->cu.stream) != CUDA_SUCCESS) return -1;
        return *eng->h_argmax_pinned;
    }
    if (eng->cu.stream && eng->cu.cuStreamSynchronize) {
        if (eng->cu.cuStreamSynchronize(eng->cu.stream) != CUDA_SUCCESS) return -1;
    }
    int32_t idx = -1;
    if (eng->cu.cuMemcpyDtoH(&idx, eng->d_argmax_idx, sizeof(int32_t)) != CUDA_SUCCESS) {
        return -1;
    }
    return idx;
}

static int gpu_fetch_logits_f32(VidaEngine *eng) {
    if (eng->cu.stream && eng->cu.cuStreamSynchronize) {
        CU_CHECK(eng->cu.cuStreamSynchronize(eng->cu.stream), "sync before logits dtoh");
    }
    size_t nbytes = (size_t)eng->hdr.vocab_size * sizeof(uint16_t);
    CU_CHECK(eng->cu.cuMemcpyDtoH(eng->h_logits_f16, eng->d_logits, nbytes), "dtoh logits");
    vida_avx2_f16_to_f32(eng->h_logits_f16, eng->h_logits_f32, (int)eng->hdr.vocab_size);
    return 0;
}

/* ============================================================================
 * 7. Sampling (Greedy GPU-Only 4-Byte Copy / Temperature + Top-P Host Sampling)
 * ============================================================================ */

static uint64_t g_rng_state = 0x853c49e6748fea9bULL;

static inline float rng_uniform01(void) {
    uint64_t x = g_rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng_state = x;
    return (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}

typedef struct ProbIdx {
    float   p;
    int32_t id;
} ProbIdx;

static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const ProbIdx *)a)->p;
    float pb = ((const ProbIdx *)b)->p;
    return (pa > pb) ? -1 : (pa < pb) ? 1 : 0;
}

static int32_t sample_next_token(VidaEngine *eng, float temp, float top_p) {
    if (temp <= 0.0f) {
        return gpu_read_argmax_idx(eng);
    }
    if (gpu_fetch_logits_f32(eng) != 0) return -1;

    int V = (int)eng->hdr.vocab_size;
    float *logits = eng->h_logits_f32;
    float inv_t = 1.0f / temp;

    float max_l = -1e30f;
    for (int i = 0; i < V; ++i) {
        float v = logits[i] * inv_t;
        logits[i] = v;
        if (v > max_l) max_l = v;
    }

    double sum_exp = 0.0;
    for (int i = 0; i < V; ++i) {
        float e = expf(logits[i] - max_l);
        logits[i] = e;
        sum_exp += (double)e;
    }
    float inv_sum = (float)(1.0 / (sum_exp + 1e-30));

    ProbIdx cands[2048];
    int nc = 0;
    for (int i = 0; i < V; ++i) {
        float p = logits[i] * inv_sum;
        if (p >= 1e-6f && nc < 2048) {
            cands[nc].p  = p;
            cands[nc].id = i;
            nc++;
        }
    }
    if (nc == 0) {
        int best_i = 0;
        for (int i = 1; i < V; ++i) if (logits[i] > logits[best_i]) best_i = i;
        return best_i;
    }

    qsort(cands, (size_t)nc, sizeof(ProbIdx), cmp_prob_desc);

    float cum = 0.0f;
    int keep = nc;
    if (top_p > 0.0f && top_p < 1.0f) {
        for (int i = 0; i < nc; ++i) {
            cum += cands[i].p;
            if (cum >= top_p) {
                keep = i + 1;
                break;
            }
        }
    } else {
        for (int i = 0; i < nc; ++i) cum += cands[i].p;
    }

    float r = rng_uniform01() * cum;
    float acc = 0.0f;
    for (int i = 0; i < keep; ++i) {
        acc += cands[i].p;
        if (r <= acc) return cands[i].id;
    }
    return cands[keep - 1].id;
}

/* ============================================================================
 * 8. Streaming UTF-8 Console Emitter (Zero Split-Codepoint Mojibake)
 * ============================================================================ */

typedef struct Utf8Stream {
    uint8_t buf[16];
    int     len;
} Utf8Stream;

static int utf8_expected_len(uint8_t b0) {
    if (b0 < 0x80u) return 1;
    if ((b0 & 0xE0u) == 0xC0u) return 2;
    if ((b0 & 0xF0u) == 0xE0u) return 3;
    if ((b0 & 0xF8u) == 0xF0u) return 4;
    return 1;
}

static void utf8_stream_push(Utf8Stream *us, const uint8_t *bytes, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (us->len < (int)sizeof(us->buf)) {
            us->buf[us->len++] = bytes[i];
        }
        int need = utf8_expected_len(us->buf[0]);
        if (us->len >= need) {
            fwrite(us->buf, 1, (size_t)need, stdout);
            int rem = us->len - need;
            if (rem > 0) memmove(us->buf, us->buf + need, (size_t)rem);
            us->len = rem;
        }
    }
    fflush(stdout);
}

static void utf8_stream_flush(Utf8Stream *us) {
    if (us->len > 0) {
        fwrite(us->buf, 1, (size_t)us->len, stdout);
        us->len = 0;
        fflush(stdout);
    }
}

/* ============================================================================
 * 9. --selftest: BPE Parity + 32L PPL & Logit Cosine + Live Speed Benchmark
 * ============================================================================ */

static int run_selftest(
    const char *vidac_path,
    const char *vidatok_path,
    const char *cubin_path,
    const char *golden_path,
    const char *bench_json_path)
{
    printf("========================================================================\n");
    printf("  VIDA-Turing v0.4.2 Pure-C11 Native Engine --selftest (Qwen3.5-4B)\n");
    printf("========================================================================\n");

    if (vida_avx2_self_check() != 0) return 1;

    VidaTokenizer tok;
    if (vidatok_load(&tok, vidatok_path) != 0) return 1;

    FILE *gf = fopen(golden_path, "rb");
    if (!gf) {
        fprintf(stderr, "[selftest] ERROR: cannot open %s\n", golden_path);
        vidatok_free(&tok);
        return 1;
    }
    fseek(gf, 0, SEEK_END);
    long gsz_l = ftell(gf);
    rewind(gf);
    if (gsz_l < (long)sizeof(VidacGoldenHeader)) {
        fclose(gf); vidatok_free(&tok); return 1;
    }
    uint8_t *gbuf = (uint8_t *)malloc((size_t)gsz_l);
    if (!gbuf || fread(gbuf, 1, (size_t)gsz_l, gf) != (size_t)gsz_l) {
        fprintf(stderr, "[selftest] ERROR: failed reading %s\n", golden_path);
        free(gbuf); fclose(gf); vidatok_free(&tok); return 1;
    }
    fclose(gf);

    VidacGoldenHeader gh;
    memcpy(&gh, gbuf, sizeof(gh));
    if (gh.magic != VIDAGOLD_MAGIC || gh.version != VIDAGOLD_VERSION) {
        fprintf(stderr, "[selftest] ERROR: bad golden_parity.bin magic=0x%08X\n", gh.magic);
        free(gbuf); vidatok_free(&tok); return 1;
    }

    const VidacGoldenPromptDesc *pdescs = (const VidacGoldenPromptDesc *)(gbuf + gh.prompt_descs_off);
    const char    *utf8_blob   = (const char    *)(gbuf + gh.utf8_text_blob_off);
    const int32_t *ids_blob    = (const int32_t *)(gbuf + gh.token_ids_blob_off);
    const float   *ref_logits  = (const float   *)(gbuf + gh.logits_fp32_off);

    /* Gate C2: Verify 16/16 BPE prompt tokenizations */
    printf("\n[1/4] Verifying Pure-C BPE Tokenizer vs HuggingFace AutoTokenizer (%u prompts)...\n", gh.num_prompts);
    int bpe_exact_prompts = 0;
    int bpe_total_mismatches = 0;
    int32_t enc_buf[4096];

    for (uint32_t pi = 0; pi < gh.num_prompts; ++pi) {
        const VidacGoldenPromptDesc *pd = &pdescs[pi];
        const char *txt = utf8_blob + pd->text_offset;
        const int32_t *ref_ids = ids_blob + pd->ids_offset;

        int got_n = vidatok_encode(&tok, txt, pd->text_len, enc_buf, 4096);
        int mismatch = 0;
        if (got_n != (int)pd->num_tokens) {
            mismatch = 1;
            bpe_total_mismatches += abs(got_n - (int)pd->num_tokens);
        } else {
            for (uint32_t k = 0; k < pd->num_tokens; ++k) {
                if (enc_buf[k] != ref_ids[k]) {
                    mismatch = 1;
                    bpe_total_mismatches++;
                }
            }
        }
        if (!mismatch) {
            bpe_exact_prompts++;
        } else {
            printf("  [MISMATCH] prompt %u (%s): got %d tokens vs ref %u tokens\n",
                   pi, pd->group_id == 0 ? "TEST-A" : "TEST-B", got_n, pd->num_tokens);
        }
    }
    printf("  => BPE Parity: %d/%u prompts exact | total_mismatches = %d\n",
           bpe_exact_prompts, gh.num_prompts, bpe_total_mismatches);

    /* 2. Load .vidac via Win32 mmap + bulk H2D upload + CUDA Graph build */
    printf("\n[2/4] Loading .vidac via Win32 mmap + CUDA Driver H2D upload + CUDA Graphs...\n");
    VidaEngine eng;
    if (engine_load_vidac(&eng, vidac_path, cubin_path, 2048) != 0) {
        free(gbuf); vidatok_free(&tok); return 1;
    }
    printf("  => GPU: %s (CUDA Graphs: %s)\n", eng.cu.gpu_name, eng.g_decode.ready ? "ENABLED" : "fallback");
    printf("  => Load time: total=%.1f ms (mmap=%.1f ms, H2D=%.1f ms, graphs=%.1f ms, %.2f GiB)\n",
           eng.total_load_ms, eng.mmap_ms, eng.h2d_ms, eng.graph_build_ms,
           (double)eng.weights_bytes / (1024.0 * 1024.0 * 1024.0));
    printf("  => VRAM: process=%zu MiB (exact alloc=%zu MiB) | free=%zu MiB / %zu MiB\n",
           eng.vram_delta_mib, eng.vram_allocated_mib, eng.vram_free_after_mib, eng.vram_total_mib);

    /* 3. Run all 4 TEST-A prompts for exact 32-layer Perplexity, NLL, and Last-Token Cosine */
    printf("\n[3/4] Evaluating 32-layer TEST-A Perplexity & Last-Token Logit Cosine vs Python v0.4.2...\n");
    double total_nll = 0.0;
    uint32_t total_pred = 0;
    double prompt_nlls[4]    = {0};
    double prompt_cos[4]     = {0};
    int32_t prompt_argmax[4] = {-1, -1, -1, -1};
    int argmax_matches       = 0;
    const int V = (int)eng.hdr.vocab_size;

    for (uint32_t pi = 0; pi < gh.num_test_a; ++pi) {
        const VidacGoldenPromptDesc *pd = &pdescs[pi];
        const int32_t *pids = ids_blob + pd->ids_offset;
        if (engine_reset_state(&eng) != 0) { engine_free(&eng); free(gbuf); vidatok_free(&tok); return 1; }

        double p_nll = 0.0;
        for (uint32_t t = 0; t < pd->num_tokens; ++t) {
            if (forward_token_gpu(&eng, pids[t], (int32_t)t, 1) != 0) {
                engine_free(&eng); free(gbuf); vidatok_free(&tok); return 1;
            }
            if (gpu_fetch_logits_f32(&eng) != 0) {
                engine_free(&eng); free(gbuf); vidatok_free(&tok); return 1;
            }

            if (t + 1 < pd->num_tokens) {
                int32_t target = pids[t + 1];
                float max_v = -1e30f;
                for (int i = 0; i < V; ++i) if (eng.h_logits_f32[i] > max_v) max_v = eng.h_logits_f32[i];
                double sum_exp = 0.0;
                for (int i = 0; i < V; ++i) sum_exp += exp((double)(eng.h_logits_f32[i] - max_v));
                double nll_t = (double)(max_v - eng.h_logits_f32[target]) + log(sum_exp);
                p_nll += nll_t;
                total_nll += nll_t;
                total_pred++;
            } else {
                const float *ref_l = ref_logits + (size_t)pi * (size_t)V;
                double dot = 0.0, na = 0.0, nb = 0.0;
                int32_t best_id = 0;
                float best_val = eng.h_logits_f32[0];
                for (int i = 0; i < V; ++i) {
                    double a = (double)eng.h_logits_f32[i];
                    double b = (double)ref_l[i];
                    dot += a * b; na += a * a; nb += b * b;
                    if (eng.h_logits_f32[i] > best_val) { best_val = eng.h_logits_f32[i]; best_id = i; }
                }
                prompt_cos[pi]    = dot / (sqrt(na) * sqrt(nb) + 1e-30);
                prompt_argmax[pi] = best_id;
                if (best_id == pd->ref_last_argmax) argmax_matches++;
            }
        }
        prompt_nlls[pi] = p_nll / (double)(pd->num_tokens - 1u);
        printf("  TEST-A[%u]: len=%2u | NLL=%.4f (ref %.4f) | last_cos=%.6f | argmax=%d (ref %d)\n",
               pi, pd->num_tokens, prompt_nlls[pi], pd->ref_prompt_nll,
               prompt_cos[pi], prompt_argmax[pi], pd->ref_last_argmax);
    }

    double tok_weighted_nll = total_nll / (double)total_pred;
    double tok_weighted_ppl = exp(tok_weighted_nll);
    double mean_nll = 0.0;
    for (uint32_t i = 0; i < gh.num_test_a; ++i) mean_nll += prompt_nlls[i];
    mean_nll /= (double)gh.num_test_a;
    double ppl      = exp(mean_nll);
    double mean_cos = 0.25 * (prompt_cos[0] + prompt_cos[1] + prompt_cos[2] + prompt_cos[3]);
    double min_cos  = prompt_cos[0];
    for (int i = 1; i < 4; ++i) if (prompt_cos[i] < min_cos) min_cos = prompt_cos[i];

    printf("  => TEST-A Summary (%u pred tokens): Mean NLL=%.4f (ref %.4f) | PPL=%.4f (ref %.4f) | tok_w_PPL=%.4f | Mean Cos=%.6f (min=%.6f) | Argmax=%d/4\n",
           total_pred, mean_nll, gh.ref_test_a_mean_nll, ppl, gh.ref_test_a_ppl, tok_weighted_ppl, mean_cos, min_cos, argmax_matches);

    /* 4. Live Autoregressive Decode Benchmark (36 tokens on TEST-A[0], CUDA Graph + 4B DtoH!) */
    printf("\n[4/4] Benchmarking 36-token Autoregressive Greedy Decode on TEST-A[0]...\n");
    const int N_GEN = 36;
    const VidacGoldenPromptDesc *p0 = &pdescs[0];
    const int32_t *p0_ids = ids_blob + p0->ids_offset;

    /* Warmup pass */
    engine_reset_state(&eng);
    for (uint32_t t = 0; t < p0->num_tokens; ++t) {
        forward_token_gpu(&eng, p0_ids[t], (int32_t)t, (t + 1 == p0->num_tokens) ? 1 : 0);
    }
    int32_t warm_tok = gpu_read_argmax_idx(&eng);
    forward_token_gpu(&eng, warm_tok, (int32_t)p0->num_tokens, 1);
    (void)gpu_read_argmax_idx(&eng);

    /* Timed run */
    engine_reset_state(&eng);
    double t_prefill0 = now_ms();
    for (uint32_t t = 0; t < p0->num_tokens; ++t) {
        if (forward_token_gpu(&eng, p0_ids[t], (int32_t)t, (t + 1 == p0->num_tokens) ? 1 : 0) != 0) {
            engine_free(&eng); free(gbuf); vidatok_free(&tok); return 1;
        }
    }
    int32_t next_tok = gpu_read_argmax_idx(&eng);
    double prefill_ms = now_ms() - t_prefill0;

    int32_t gen_ids[64];
    double  step_ms[64];
    double  step_ms_sorted[64];
    gen_ids[0] = next_tok;

    double t_dec0 = now_ms();
    for (int s = 0; s < N_GEN; ++s) {
        double ts0 = now_ms();
        int32_t pos = (int32_t)p0->num_tokens + s;
        if (forward_token_gpu(&eng, next_tok, pos, 1) != 0) {
            engine_free(&eng); free(gbuf); vidatok_free(&tok); return 1;
        }
        next_tok = gpu_read_argmax_idx(&eng);
        step_ms[s] = now_ms() - ts0;
        step_ms_sorted[s] = step_ms[s];
        if (s + 1 < N_GEN) gen_ids[s + 1] = next_tok;
    }
    double total_dec_ms = now_ms() - t_dec0;

    qsort(step_ms_sorted, (size_t)N_GEN, sizeof(double), cmp_double_asc);
    double mean_step_ms   = total_dec_ms / (double)N_GEN;
    double median_step_ms = 0.5 * (step_ms_sorted[N_GEN / 2 - 1] + step_ms_sorted[N_GEN / 2]);
    double tok_s_mean     = 1000.0 / mean_step_ms;
    double tok_s_median   = 1000.0 / median_step_ms;

    size_t final_free_b = 0, final_total_b = 0;
    eng.cu.cuMemGetInfo(&final_free_b, &final_total_b);
    size_t final_free_mib = final_free_b / (1024u * 1024u);
    size_t final_proc_mib = eng.vram_delta_mib;

    char *gen_preview = vidatok_decode_alloc(&tok, gen_ids, N_GEN, 1);

    printf("  => Prefill (%u tokens): %.1f ms (%.1f tok/s)\n",
           p0->num_tokens, prefill_ms, (double)p0->num_tokens * 1000.0 / prefill_ms);
    printf("  => Decode  (%d tokens): mean=%.2f ms/tok (%.2f tok/s) | median=%.2f ms/tok (%.2f tok/s)\n",
           N_GEN, mean_step_ms, tok_s_mean, median_step_ms, tok_s_median);
    printf("  => VRAM: process=%zu MiB (exact alloc=%zu MiB) | free=%zu MiB / %zu MiB\n",
           final_proc_mib, eng.vram_allocated_mib, final_free_mib, eng.vram_total_mib);
    printf("  => Sample continuation: \"%.160s\"\n", gen_preview ? gen_preview : "");

    /* Gate verdicts */
    int pass_c2 = (bpe_exact_prompts == (int)gh.num_prompts && bpe_total_mismatches == 0);
    int pass_c3 = (mean_cos >= 0.9985 && ppl <= 42.50);
    int pass_c4 = ((eng.total_load_ms / 1000.0) <= 3.5 && tok_s_mean >= 30.0 && final_proc_mib <= 2500u);

    printf("\n========================================================================\n");
    printf("  VERDICT: C2(BPE)=%s | C3(Parity/PPL)=%s | C4(Load/Speed/VRAM)=%s\n",
           pass_c2 ? "PASS" : "FAIL", pass_c3 ? "PASS" : "FAIL", pass_c4 ? "PASS" : "FAIL");
    printf("========================================================================\n");

    /* Write artifacts\pure_c_engine_bench.json */
    FILE *jf = fopen(bench_json_path, "wb");
    if (jf) {
        fprintf(jf, "{\n");
        fprintf(jf, "  \"engine\": \"vida_qwen35.exe (Pure C11 + Win32 mmap + CUDA Graphs + nvcuda.dll, ZERO Python/PyTorch/cuBLAS)\",\n");
        fprintf(jf, "  \"gpu\": \"%s\",\n", eng.cu.gpu_name);
        fprintf(jf, "  \"cuda_graphs_enabled\": %s,\n", eng.g_decode.ready ? "true" : "false");
        fprintf(jf, "  \"bpe_parity\": {\n");
        fprintf(jf, "    \"prompts_tested\": %u,\n", gh.num_prompts);
        fprintf(jf, "    \"prompts_exact\": %d,\n", bpe_exact_prompts);
        fprintf(jf, "    \"total_token_mismatches\": %d,\n", bpe_total_mismatches);
        fprintf(jf, "    \"pass_c2\": %s\n", pass_c2 ? "true" : "false");
        fprintf(jf, "  },\n");
        fprintf(jf, "  \"load\": {\n");
        fprintf(jf, "    \"weights_bytes\": %zu,\n", eng.weights_bytes);
        fprintf(jf, "    \"mmap_ms\": %.2f,\n", eng.mmap_ms);
        fprintf(jf, "    \"h2d_ms\": %.2f,\n", eng.h2d_ms);
        fprintf(jf, "    \"graph_build_ms\": %.2f,\n", eng.graph_build_ms);
        fprintf(jf, "    \"total_load_ms\": %.2f,\n", eng.total_load_ms);
        fprintf(jf, "    \"total_load_s\": %.4f\n", eng.total_load_ms / 1000.0);
        fprintf(jf, "  },\n");
        fprintf(jf, "  \"test_a_parity\": {\n");
        fprintf(jf, "    \"pred_tokens\": %u,\n", total_pred);
        fprintf(jf, "    \"c_mean_nll\": %.6f,\n", mean_nll);
        fprintf(jf, "    \"ref_mean_nll\": %.6f,\n", gh.ref_test_a_mean_nll);
        fprintf(jf, "    \"c_perplexity\": %.4f,\n", ppl);
        fprintf(jf, "    \"ref_perplexity\": %.4f,\n", gh.ref_test_a_ppl);
        fprintf(jf, "    \"c_tok_weighted_perplexity\": %.4f,\n", tok_weighted_ppl);
        fprintf(jf, "    \"mean_last_logit_cosine\": %.6f,\n", mean_cos);
        fprintf(jf, "    \"min_last_logit_cosine\": %.6f,\n", min_cos);
        fprintf(jf, "    \"last_argmax_matches\": %d,\n", argmax_matches);
        fprintf(jf, "    \"per_prompt\": [\n");
        for (int i = 0; i < 4; ++i) {
            fprintf(jf, "      {\"idx\": %d, \"c_nll\": %.6f, \"ref_nll\": %.6f, \"last_cosine\": %.6f, \"c_argmax\": %d, \"ref_argmax\": %d}%s\n",
                    i, prompt_nlls[i], pdescs[i].ref_prompt_nll, prompt_cos[i],
                    prompt_argmax[i], pdescs[i].ref_last_argmax, (i < 3) ? "," : "");
        }
        fprintf(jf, "    ],\n");
        fprintf(jf, "    \"pass_c3\": %s\n", pass_c3 ? "true" : "false");
        fprintf(jf, "  },\n");
        fprintf(jf, "  \"decode_benchmark\": {\n");
        fprintf(jf, "    \"prompt_tokens\": %u,\n", p0->num_tokens);
        fprintf(jf, "    \"prefill_ms\": %.2f,\n", prefill_ms);
        fprintf(jf, "    \"generated_tokens\": %d,\n", N_GEN);
        fprintf(jf, "    \"mean_ms_per_tok\": %.3f,\n", mean_step_ms);
        fprintf(jf, "    \"median_ms_per_tok\": %.3f,\n", median_step_ms);
        fprintf(jf, "    \"mean_tok_s\": %.2f,\n", tok_s_mean);
        fprintf(jf, "    \"median_tok_s\": %.2f,\n", tok_s_median);
        fprintf(jf, "    \"vram_used_mib\": %zu,\n", final_proc_mib);
        fprintf(jf, "    \"vram_allocated_mib\": %zu,\n", eng.vram_allocated_mib);
        fprintf(jf, "    \"vram_wddm_system_used_mib\": %zu,\n", eng.vram_system_used_mib);
        fprintf(jf, "    \"vram_free_mib\": %zu,\n", final_free_mib);
        fprintf(jf, "    \"vram_total_mib\": %zu,\n", eng.vram_total_mib);
        fprintf(jf, "    \"pass_c4\": %s\n", pass_c4 ? "true" : "false");
        fprintf(jf, "  },\n");
        fprintf(jf, "  \"all_gates_pass\": %s\n", (pass_c2 && pass_c3 && pass_c4) ? "true" : "false");
        fprintf(jf, "}\n");
        fclose(jf);
        printf("  => Saved %s\n", bench_json_path);
    } else {
        fprintf(stderr, "[selftest] WARNING: could not write %s\n", bench_json_path);
    }

    free(gen_preview);
    engine_free(&eng);
    free(gbuf);
    vidatok_free(&tok);
    return (pass_c2 && pass_c3 && pass_c4) ? 0 : 2;
}

/* ============================================================================
 * 10. Single-Prompt (-p) and Interactive Multi-Turn (--chat) CLI Modes
 * ============================================================================ */

static int build_turn_tokens(
    const VidaTokenizer *tok,
    const char          *system_prompt,
    const char          *user_prompt,
    int                  is_first_turn,
    int                  no_think,
    int32_t             *out_ids,
    int                  max_ids)
{
    size_t cap = strlen(user_prompt) + (system_prompt ? strlen(system_prompt) : 0) + 256;
    char *buf = (char *)malloc(cap);
    if (!buf) return -1;

    if (is_first_turn && system_prompt && system_prompt[0]) {
        snprintf(buf, cap,
                 "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                 system_prompt, user_prompt, no_think ? "<think>\n\n</think>\n\n" : "");
    } else if (is_first_turn) {
        snprintf(buf, cap,
                 "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                 user_prompt, no_think ? "<think>\n\n</think>\n\n" : "");
    } else {
        snprintf(buf, cap,
                 "\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                 user_prompt, no_think ? "<think>\n\n</think>\n\n" : "");
    }

    int n = vidatok_encode(tok, buf, strlen(buf), out_ids, max_ids);
    free(buf);
    return n;
}

static int run_generation_turn(
    VidaEngine          *eng,
    const VidaTokenizer *tok,
    const int32_t       *prompt_ids,
    int                  prompt_len,
    int                 *io_pos,
    int                  max_new_tokens,
    float                temp,
    float                top_p,
    double              *out_prefill_ms,
    double              *out_decode_tok_s,
    int                 *out_gen_count)
{
    int pos = *io_pos;
    if (pos + prompt_len + 1 >= eng->max_seq) {
        fprintf(stderr, "\n[engine] Context full (%d / %d). Use /reset.\n", pos, eng->max_seq);
        return -1;
    }

    double t_p0 = now_ms();
    for (int t = 0; t < prompt_len; ++t) {
        int need_l = (t + 1 == prompt_len) ? 1 : 0;
        if (forward_token_gpu(eng, prompt_ids[t], pos, need_l) != 0) return -1;
        pos++;
    }
    int32_t next_tok = sample_next_token(eng, temp, top_p);
    double prefill_ms = now_ms() - t_p0;

    Utf8Stream us;
    memset(&us, 0, sizeof(us));

    int gen_count = 0;
    double t_d0 = now_ms();
    int decode_steps = 0;

    for (int step = 0; step < max_new_tokens; ++step) {
        if (next_tok < 0 ||
            (uint32_t)next_tok == eng->hdr.eos_token_id ||
            (uint32_t)next_tok == eng->hdr.im_end_id) {
            if (pos < eng->max_seq) {
                forward_token_gpu(eng, (int32_t)eng->hdr.im_end_id, pos, 0);
                pos++;
            }
            break;
        }

        if (!vidatok_is_special(tok, next_tok)) {
            size_t blen = 0;
            const uint8_t *b = vidatok_token_bytes(tok, next_tok, &blen);
            if (b && blen > 0) utf8_stream_push(&us, b, blen);
        }
        gen_count++;

        if (step + 1 >= max_new_tokens || pos >= eng->max_seq - 1) {
            if (pos < eng->max_seq) {
                forward_token_gpu(eng, next_tok, pos, 0);
                pos++;
            }
            if (pos < eng->max_seq) {
                forward_token_gpu(eng, (int32_t)eng->hdr.im_end_id, pos, 0);
                pos++;
            }
            break;
        }

        if (forward_token_gpu(eng, next_tok, pos, 1) != 0) return -1;
        pos++;
        next_tok = sample_next_token(eng, temp, top_p);
        decode_steps++;
    }

    utf8_stream_flush(&us);
    double dec_ms = now_ms() - t_d0;
    double tok_s = (decode_steps > 0 && dec_ms > 1e-3)
                 ? ((double)decode_steps * 1000.0 / dec_ms)
                 : ((prefill_ms > 1e-3) ? (1000.0 / prefill_ms) : 0.0);

    *io_pos = pos;
    if (out_prefill_ms)   *out_prefill_ms   = prefill_ms;
    if (out_decode_tok_s) *out_decode_tok_s = tok_s;
    if (out_gen_count)    *out_gen_count    = gen_count;
    return 0;
}

static int read_console_line_utf8(char *out, size_t out_cap) {
    HANDLE hIn = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode = 0;
    if (hIn != INVALID_HANDLE_VALUE && GetConsoleMode(hIn, &mode)) {
        wchar_t wbuf[2048];
        DWORD nread = 0;
        if (!ReadConsoleW(hIn, wbuf, 2047, &nread, NULL) || nread == 0) return 0;
        while (nread > 0 && (wbuf[nread - 1] == L'\r' || wbuf[nread - 1] == L'\n')) nread--;
        wbuf[nread] = L'\0';
        int u8len = WideCharToMultiByte(CP_UTF8, 0, wbuf, (int)nread, out, (int)out_cap - 1, NULL, NULL);
        if (u8len < 0) u8len = 0;
        out[u8len] = '\0';
        return 1;
    }
    if (!fgets(out, (int)out_cap, stdin)) return 0;
    size_t l = strlen(out);
    while (l > 0 && (out[l - 1] == '\r' || out[l - 1] == '\n')) out[--l] = '\0';
    return 1;
}

static void print_usage(void) {
    printf(
        "VIDA-Turing v0.4.2 Pure-C11 Engine (Qwen/Qwen3.5-4B, ZERO Python/PyTorch)\n"
        "Usage:\n"
        "  vida_qwen35.exe --selftest\n"
        "  vida_qwen35.exe -p \"<prompt>\" [--max-tokens N] [--temp T] [--top-p P] [--no-think]\n"
        "  vida_qwen35.exe --chat [--no-think] [--max-tokens N] [--temp T] [--top-p P]\n"
        "  vida_qwen35.exe --cpu-check\n"
        "Options:\n"
        "  --max-tokens N    Maximum tokens to generate (default: 160)\n"
        "  --temp T          Sampling temperature, 0 = greedy GPU argmax (default: 0.0)\n"
        "  --top-p P         Nucleus sampling top-p when temp > 0 (default: 0.9)\n"
        "  --no-think        Skip <think> reasoning block\n"
        "  --system \"...\"    Optional system prompt\n"
        "  --seed S          RNG seed for temp > 0\n"
        "  --max-seq N       KV cache sequence capacity (default: 2048)\n"
    );
}

int main(void) {
    SetConsoleOutputCP(65001u);
    SetConsoleCP(65001u);
    timer_init();

    int argc = 0;
    char **argv = NULL;
    if (get_utf8_args(&argc, &argv) != 0) {
        fprintf(stderr, "ERROR: failed parsing UTF-8 command line\n");
        return 1;
    }

    char repo_root[MAX_PATH];
    resolve_repo_root(repo_root, sizeof(repo_root));

    char vidac_path[MAX_PATH];
    char vidatok_path[MAX_PATH];
    char cubin_path[MAX_PATH];
    char golden_path[MAX_PATH];
    char bench_json_path[MAX_PATH];

    snprintf(vidac_path,      sizeof(vidac_path),      "%s\\native_c\\qwen35_4b_v4.vidac",           repo_root);
    snprintf(vidatok_path,    sizeof(vidatok_path),    "%s\\native_c\\qwen35_bpe.vidatok",           repo_root);
    snprintf(cubin_path,      sizeof(cubin_path),      "%s\\native_c\\vida_qwen35_c_sm75.cubin",     repo_root);
    snprintf(golden_path,     sizeof(golden_path),     "%s\\native_c\\golden_parity.bin",            repo_root);
    snprintf(bench_json_path, sizeof(bench_json_path), "%s\\artifacts\\pure_c_engine_bench.json",    repo_root);

    int mode_selftest  = 0;
    int mode_chat      = 0;
    int mode_cpu_check = 0;
    int no_think       = 0;
    int max_tokens     = 160;
    int max_seq        = 2048;
    float temp         = 0.0f;
    float top_p        = 0.9f;
    const char *prompt = NULL;
    const char *sys_p  = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--selftest") == 0) {
            mode_selftest = 1;
        } else if (strcmp(argv[i], "--chat") == 0) {
            mode_chat = 1;
        } else if (strcmp(argv[i], "--cpu-check") == 0) {
            mode_cpu_check = 1;
        } else if (strcmp(argv[i], "--no-think") == 0) {
            no_think = 1;
        } else if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--prompt") == 0) && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) {
            sys_p = argv[++i];
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            max_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) {
            max_seq = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            temp = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            top_p = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            g_rng_state = (uint64_t)strtoull(argv[++i], NULL, 10) | 1ULL;
        } else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            snprintf(vidac_path, sizeof(vidac_path), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--tok") == 0 && i + 1 < argc) {
            snprintf(vidatok_path, sizeof(vidatok_path), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--cubin") == 0 && i + 1 < argc) {
            snprintf(cubin_path, sizeof(cubin_path), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--golden") == 0 && i + 1 < argc) {
            snprintf(golden_path, sizeof(golden_path), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--bench-out") == 0 && i + 1 < argc) {
            snprintf(bench_json_path, sizeof(bench_json_path), "%s", argv[++i]);
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage();
            free_utf8_args(argc, argv);
            return 0;
        }
    }

    int rc = 0;
    if (mode_cpu_check) {
        rc = vida_avx2_self_check();
    } else if (mode_selftest) {
        rc = run_selftest(vidac_path, vidatok_path, cubin_path, golden_path, bench_json_path);
    } else if (prompt != NULL) {
        VidaTokenizer tok;
        VidaEngine eng;
        if (vidatok_load(&tok, vidatok_path) != 0) { free_utf8_args(argc, argv); return 1; }
        if (engine_load_vidac(&eng, vidac_path, cubin_path, max_seq) != 0) {
            vidatok_free(&tok); free_utf8_args(argc, argv); return 1;
        }

        int32_t prompt_ids[2048];
        int plen = build_turn_tokens(&tok, sys_p, prompt, 1, no_think, prompt_ids, 2048);
        if (plen <= 0) {
            fprintf(stderr, "[prompt] ERROR: tokenization failed\n");
            engine_free(&eng); vidatok_free(&tok); free_utf8_args(argc, argv); return 1;
        }

        int pos = 0;
        double prefill_ms = 0.0, tok_s = 0.0;
        int n_gen = 0;
        rc = run_generation_turn(&eng, &tok, prompt_ids, plen, &pos, max_tokens, temp, top_p,
                                 &prefill_ms, &tok_s, &n_gen);

        printf("\n[load: %.2fs | prefill: %.1fms (%d tok) | decode: %.2f tok/s (%d tok) | VRAM: %zu MiB]\n",
               eng.total_load_ms / 1000.0, prefill_ms, plen, tok_s, n_gen, eng.vram_delta_mib);

        engine_free(&eng);
        vidatok_free(&tok);
    } else if (mode_chat) {
        VidaTokenizer tok;
        VidaEngine eng;
        if (vidatok_load(&tok, vidatok_path) != 0) { free_utf8_args(argc, argv); return 1; }
        if (engine_load_vidac(&eng, vidac_path, cubin_path, max_seq) != 0) {
            vidatok_free(&tok); free_utf8_args(argc, argv); return 1;
        }

        printf("=== Qwen3.5-4B VIDA-Turing v0.4.2 Pure-C11 Chat (%s) ===\n", eng.cu.gpu_name);
        printf("[load: %.2fs | VRAM: %zu MiB used / %zu MiB free | commands: /reset /stats /exit]\n\n",
               eng.total_load_ms / 1000.0, eng.vram_delta_mib, eng.vram_free_after_mib);

        int pos = 0;
        int is_first = 1;
        double last_tok_s = 0.0;
        char line[4096];
        int32_t prompt_ids[2048];

        for (;;) {
            printf("Tu> ");
            fflush(stdout);
            if (!read_console_line_utf8(line, sizeof(line))) break;
            if (line[0] == '\0') continue;

            if (strcmp(line, "/exit") == 0 || strcmp(line, "/quit") == 0) {
                break;
            } else if (strcmp(line, "/reset") == 0) {
                engine_reset_state(&eng);
                pos = 0;
                is_first = 1;
                printf("[state reset: pos=0]\n\n");
                continue;
            } else if (strcmp(line, "/stats") == 0) {
                size_t fb = 0, tb = 0;
                eng.cu.cuMemGetInfo(&fb, &tb);
                printf("[pos: %d/%d | last decode: %.2f tok/s | VRAM: %zu MiB process / %zu MiB free]\n\n",
                       pos, eng.max_seq, last_tok_s,
                       eng.vram_delta_mib, fb / (1024u * 1024u));
                continue;
            }

            int plen = build_turn_tokens(&tok, sys_p, line, is_first, no_think, prompt_ids, 2048);
            if (plen <= 0) {
                printf("[tokenization error]\n");
                continue;
            }
            printf("VIDA> ");
            fflush(stdout);
            double prefill_ms = 0.0, tok_s = 0.0;
            int n_gen = 0;
            if (run_generation_turn(&eng, &tok, prompt_ids, plen, &pos, max_tokens, temp, top_p,
                                    &prefill_ms, &tok_s, &n_gen) == 0) {
                is_first = 0;
                last_tok_s = tok_s;
                printf("\n[pos: %d/%d | decode: %.2f tok/s | VRAM: %zu MiB]\n\n",
                       pos, eng.max_seq, tok_s, eng.vram_delta_mib);
            }
        }

        engine_free(&eng);
        vidatok_free(&tok);
    } else {
        print_usage();
    }

    free_utf8_args(argc, argv);
    return rc;
}
