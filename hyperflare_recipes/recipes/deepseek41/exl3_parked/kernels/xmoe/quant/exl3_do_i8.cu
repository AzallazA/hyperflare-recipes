// Copyright (c) 2026 Diffbot. MIT License (recipe LICENSE). Uses device code from ExLlamaV3 (kernels/xmoe, MIT, see
// kernels/xmoe/LICENSE.exllamav3). Build: kernels/build.sh xmoe_do_i8 (-> kernels/build/xmoe_do_i8), loaded by the patched
// vllm-exl3 plugin when EXL3_DO=1 and EXL3_DO_MOD=xmoe_do_i8 (serve/serve.sh: DO_INT8=1, the default).
// dof_gemm.cu (2026-10-20): restructured decode-once grouped GEMM for the EXL3 MoE prefill path,
// with FP8 (e4m3) / INT8 (s8) tensor-core math and an exact-FP16 control mode. Drop-in for kernels/xmoe_do (module xmoe_do):
// same do_moe() signature and semantics, selected with EXL3_DO_MOD / EXL3_DO_DIR.
//
// Modes (DOF_DEFAULT_MODE picks the one do_moe() uses; env EXL3_DOF_MODE overrides it at runtime, EXL3_DOF_VARIANT the ring depth):
//   DOF_F16 (0)  fp16 A x fp16 decoded weights, f32 accumulate (mma m16n8k16). Same accumulation order as xmoe_do -> BIT-EXACT
//                with it. Isolates the structural changes below (the lossless option).
//   DOF_S8B (1)  s8 A (one fp32 scale per row x 128-wide K slab, absmax/127, DeepSeek-style 1x128) x s8 weights (fixed codebook
//                scale: MUL1 36.78125 = 127/3.453125, MCG 32.15625 = 127/3.949219), mma m16n8k32 s8 -> s32 per slab, then
//                f32 += (s32 as float) * slab scale. The partial's int->float uses the 1.5*2^23 magic constant as the MMA's C input
//                (|partial| <= 128*127*128 < 2^22, exact), so the per-slab dequant is one FADD + one FFMA per accumulator.
//   DOF_S8R (2)  s8 A with ONE scale per row (absmax over the whole row), s32 accumulation over the full K, scale once at the end.
//   DOF_S8F (4)  = S8B with the magic offset folded: acc = fma(partial bits as float, s, acc) (1 FFMA per accumulator per slab
//                instead of FADD + FFMA), the accumulated 1.5*2^23 * sum(s) removed once per item from a per-lane scale sum.
//                Not exact: fp32 rounding at the offset's magnitude, ~0.05 % of the output RMS (vs ~1 % int8 error).
//   DOF_E4R (3)  e4m3 A with one scale per row (absmax/448) x e4m3 weights (unscaled: |w| <= 3.95), f32 accumulation over the full K
//                (mma m16n8k32 e4m3). Per-128 activation scales would not help e4m3: its relative precision does not depend on
//                magnitude, and a row's dynamic range (2^17 for e4m3) covers any block spread (checked on decoded weights).
//
// Structure (all modes), vs xmoe_do (CTA = 128 cols x one <= 128-row job, 2 CTAs/SM, 16 __syncthreads per 128-deep K slab,
// A streamed 16 rows at a time, trellis read with plain global loads right before use, decode and MMA in separate phases):
//   * persistent CTAs (grid = SMs x MINB), dynamic work queue (one atomicAdd per item, fetched a full slab ahead), items =
//     (GEMM g, job, 128-col N tile); the gate and up GEMMs share ONE launch (no tail between them).
//   * per K slab ONE __syncthreads: the slab's A rows (all <= 128 of them, XOR-swizzled, conflict-free ldmatrix), the trellis of the
//     NEXT slab and (S8B) the slab's activation scales arrive by cp.async into an NS-stage ring, issued NS-1 slabs ahead; the
//     pipeline runs across item boundaries, so there is no per-CTA prologue after the first item.
//   * every warp owns 16 columns x all rows (decode once per CTA per weight, like xmoe_do) and interleaves, inside one unrolled block,
//     the MMAs of 16-row chunk mc of the current slab with the decode of trellis tile mc of the NEXT slab (registers Bn), so the
//     ALU (decode) and tensor pipes overlap inside each warp instead of across phases.
//   * 8-bit modes: the fp8/int8 activation is written by the gather / act stages in a permuted-K layout (validated on
//     GPU 2026-10-18): inside each 32-group, logical MMA slot 4q+j <-> physical k = 2q + (j&1) + 8(j>>1), so the decoded fp16 B
//     fragments of two k16 tiles pack into m16n8k32 B registers without shuffles.
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <type_traits>
#include "util.h"
#include "util.cuh"
#include "ptx.cuh"
#include "quant/exl3_dq.cuh"
#include "quant/exl3_moe_common.cuh"
#include "quant/hadamard_inner.cuh"

#define DOF_F16 0
#define DOF_S8B 1
#define DOF_S8R 2
#define DOF_E4R 3
#define DOF_S8F 4

#ifndef DOF_DEFAULT_MODE
#define DOF_DEFAULT_MODE DOF_S8B
#endif
#ifndef DOF_DEFAULT_VARIANT
#define DOF_DEFAULT_VARIANT 0
#endif
#ifndef DOF_ALL_MODES       // 1 = compile every mode (test / bench module); 0 = only DOF_DEFAULT_MODE (serving modules)
#define DOF_ALL_MODES 0
#endif
#define DOF_HAS_MODE(m) (DOF_ALL_MODES || DOF_DEFAULT_MODE == (m) || (m) == DOF_S8B || (m) == DOF_F16)

#define DOF_HSCALE 0.088388347648f   // 1 / sqrt(128)
#define DOF_MAGIC_I 0x4B400000       // 1.5 * 2^23 as float bits; MAGIC_I + p (|p| < 2^22) reads as 12582912 + p
#define DOF_MAGIC_F 12582912.0f
#define DOF_WS_MUL1 (1.0f / 36.78125f)
#define DOF_WS_MCG (1.0f / 32.15625f)

namespace dof {

// ------------------------------------------------------------------------------------------------------------------------------
// PTX helpers
// ------------------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

// 16-byte async copy, zero-filled when !valid (src-size 0: nothing is read)
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool valid)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, bool valid)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 4 : 0) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int n> __device__ __forceinline__ void wait_group() { asm volatile("cp.async.wait_group %0;\n" :: "n"(n) : "memory"); }

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// first MMA of a slab: C = the magic constant (all four accumulators)
__device__ __forceinline__ void mma_s8_magic(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    const int m = DOF_MAGIC_I;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(m), "r"(m), "r"(m), "r"(m));
}

__device__ __forceinline__ uint32_t h2u(half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

// two fp16 B fragments (k = 2q,2q+1 | 2q+8,2q+9 of one k16 tile) -> four e4m3 bytes in the permuted slot order
__device__ __forceinline__ uint32_t pack_e4m3x4(half2 lo, half2 hi)
{
    uint16_t a, b;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(a) : "r"(h2u(lo)));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b) : "r"(h2u(hi)));
    return (uint32_t) a | ((uint32_t) b << 16);
}
// ... -> four s8 (round(w * S) via one HFMA2 against the magic 1536.0: ulp 1 in [1024, 2048), RNE, low byte = two's complement)
template <int cb>
__device__ __forceinline__ uint32_t pack_s8x4(half2 lo, half2 hi)
{
    const half2 S = __float2half2_rn(cb == 2 ? 36.78125f : 32.15625f), MAG = __float2half2_rn(1536.0f);
    const half2 a = __hfma2(lo, S, MAG), b = __hfma2(hi, S, MAG);
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(r) : "r"(h2u(a)), "r"(h2u(b)));
    return r;
}

// ------------------------------------------------------------------------------------------------------------------------------
// GEMM kernel
// ------------------------------------------------------------------------------------------------------------------------------
template <int MODE> struct Tr
{
    static constexpr bool F16 = MODE == DOF_F16;
    static constexpr int ROWB = F16 ? 256 : 128;           // A bytes per row per 128-deep slab
    static constexpr int ABYTES = 128 * ROWB;               // A bytes per stage (<= 128 rows)
    static constexpr bool BLK = MODE == DOF_S8B || MODE == DOF_S8F;   // per-(row, slab) activation scales
    static constexpr int SCB = BLK ? 512 : 0;               // per-slab activation scales (128 rows)
    static constexpr int NB = F16 ? 4 : 2;                  // B registers per lane per 16x16 tile
};
template <int MODE, int bits> constexpr int stage_bytes() { return Tr<MODE>::ABYTES + 64 * 32 * bits + Tr<MODE>::SCB; }

struct GemmArgs
{
    const void* A[2];          // [R, K] fp16 (F16) or uint8 (8-bit modes, permuted-K layout)
    const float* As[2];        // S8B/S8F: [K/128, R] slab-major; S8R/E4R: [R]; F16: unused
    void* C[2];                // [R, N] fp16
    const int64_t* tr[2];      // [J] trellis base pointer per job (int16 [K/16, N/16, 16*bits])
    const int* job_row0;
    const int* job_rows;
    int G, J, K, N, R;
    const int* num_jobs;       // optional device int32 holding active job count <= J (built by xmoe_do_build_jobs)
    int* ctr;                  // caller-owned work counter, zeroed before the launch
    float wscale;
    int never;                 // INT_MAX/2: j == never + mc is a distinct never-true uniform branch per chunk (block fence)
};

struct __align__(16) ItemSm { int valid, row0, rows, ntile, g, pad0; long long trp; };   // 32 B

template <int MODE, int bits, int cb, int NS, int MINB>
__global__ void __launch_bounds__(256, MINB) dof_gemm_kernel(const GemmArgs p)
{
    using T = Tr<MODE>;
    constexpr int TB = 32 * bits;                 // trellis bytes per 16x16 tile
    constexpr int TRB = 64 * TB;                  // trellis bytes per stage (8 k16 tiles x 8 warps)
    constexpr int SB = stage_bytes<MODE, bits>();
    constexpr int NCH_TR = TRB / 16;              // 16-byte trellis chunks per stage
    constexpr int NQT = (NCH_TR + 255) / 256;     // ... per thread
    constexpr int NQA = T::F16 ? 8 : 4;           // A chunks per thread per stage
    constexpr int A_RSTEP = T::F16 ? 16 : 32;     // rows between a thread's A chunks (multiple of 8: swizzle term constant)
    constexpr int NB = T::NB;
    extern __shared__ __align__(128) uint8_t smem[];
    ItemSm* ring = reinterpret_cast<ItemSm*>(smem + NS * SB);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int J_eff = p.num_jobs ? min(p.J, p.num_jobs[0]) : p.J;
    const int ntn = p.N >> 7, S = p.K >> 7, per_g = J_eff * ntn, total = p.G * per_g;
    const int blocks_n = p.N >> 4;
    const uint32_t sbase = s2u(smem);

    // ---- work queue (thread 0): item -> descriptor in the 4-slot smem ring. Item u is fetched (atomicAdd) right after item
    //      u-1's ring write, its descriptor loaded at iteration uS-NS-1 and written to the ring at uS-NS (before that barrier):
    //      every global latency of the queue is covered by a full slab of work.
    auto describe = [&](int item, int& valid, int& row0, int& rows, int& ntile, int& g, long long& trp) {
        valid = item < total;
        row0 = 0; rows = 0; ntile = 0; g = 0; trp = 0;
        if (valid)
        {
            g = item / per_g;
            const int rem = item - g * per_g;
            const int job = rem / ntn;
            ntile = rem - job * ntn;
            row0 = p.job_row0[job];
            rows = p.job_rows[job];
            trp = (long long) (g ? p.tr[1] : p.tr[0])[job];   // select, not a dynamic param index (that spills the params)
        }
    };
    auto put = [&](int slot, int valid, int row0, int rows, int ntile, int g, long long trp) {
        ItemSm& it = ring[slot & 3];
        it.valid = valid; it.row0 = row0; it.rows = rows; it.ntile = ntile; it.g = g; it.trp = trp;
    };
    int q_item = 0, q_valid = 0, q_row0 = 0, q_rows = 0, q_ntile = 0, q_g = 0, q_u = 1; long long q_trp = 0;
    if (tid == 0)
    {
        int v, r0, rs, nt, gg; long long tp;
        describe(atomicAdd(p.ctr, 1), v, r0, rs, nt, gg, tp);
        put(0, v, r0, rs, nt, gg, tp);
        q_item = atomicAdd(p.ctr, 1);
    }
    __syncthreads();
    if (!ring[0].valid) return;

    // ---- loader state, recomputed only when the loaded item changes; per slab: base + slab * stride
    const int a_c = T::F16 ? (tid & 15) : (tid & 7);
    const int a_r0 = T::F16 ? (tid >> 4) : (tid >> 3);
    const uint32_t a_dst = (uint32_t) (a_r0 * T::ROWB + ((a_c ^ (a_r0 & 7)) << 4));
    const uint8_t* a_src[NQA];
    bool a_ok[NQA];
    const float* sc_src = nullptr;
    bool sc_ok = false, a_live = false;
    auto set_a = [&](const ItemSm& it) {
        a_live = it.valid;
        const uint8_t* A = (const uint8_t*) (it.g ? p.A[1] : p.A[0]);
        #pragma unroll
        for (int q = 0; q < NQA; ++q)
        {
            const int r = a_r0 + q * A_RSTEP;
            a_ok[q] = r < it.rows;
            a_src[q] = A + (size_t) (it.row0 + (a_ok[q] ? r : 0)) * p.K * (T::F16 ? 2 : 1) + a_c * 16;
        }
        if constexpr (T::BLK)
        {
            sc_ok = tid < it.rows;
            sc_src = (it.g ? p.As[1] : p.As[0]) + it.row0 + (sc_ok ? tid : 0);
        }
    };
    auto issue_a = [&](int stage, int slab) {
        if (!a_live) return;
        const uint32_t d = sbase + stage * SB + a_dst;
        #pragma unroll
        for (int q = 0; q < NQA; ++q) cp16(d + q * A_RSTEP * T::ROWB, a_src[q] + (size_t) slab * T::ROWB, a_ok[q]);
        if constexpr (T::BLK)
            if (tid < 128) cp4(sbase + stage * SB + T::ABYTES + TRB + tid * 4, sc_src + (size_t) slab * p.R, sc_ok);
    };
    // trellis: chunk i = tid + 256 q -> k16 row kb = i / (16 bits), byte 16 c of that row's 8 contiguous tiles
    uint32_t t_dst[NQT];
    size_t t_goff[NQT];
    const uint8_t* t_src[NQT];
    bool t_live = false;
    const size_t t_stride = (size_t) 8 * blocks_n * TB;
    #pragma unroll
    for (int q = 0; q < NQT; ++q)
    {
        const int i = tid + 256 * q;
        const int kb = i / (16 * bits), c = i - kb * (16 * bits);
        t_dst[q] = kb * (8 * TB) + c * 16;
        t_goff[q] = (size_t) kb * blocks_n * TB + c * 16;
        t_src[q] = nullptr;
    }
    auto set_t = [&](const ItemSm& it) {
        t_live = it.valid;
        const uint8_t* base = (const uint8_t*) it.trp + (size_t) it.ntile * 8 * TB;
        #pragma unroll
        for (int q = 0; q < NQT; ++q) t_src[q] = base + t_goff[q];
    };
    auto issue_t = [&](int stage, int slab) {
        if (!t_live) return;
        #pragma unroll
        for (int q = 0; q < NQT; ++q)
            if (tid + 256 * q < NCH_TR) cp16(sbase + stage * SB + T::ABYTES + t_dst[q], t_src[q] + (size_t) slab * t_stride, true);
    };

    // ---- per-lane ldmatrix offsets (XOR swizzle: chunk c of row r lives at c ^ (r & 7))
    const int lrow = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int lx = (lane >> 4) ^ (lane & 7);
    constexpr int NOFF = T::F16 ? 8 : 4;          // 8-bit: k32 step ks -> chunk 2ks + (lane>>4); F16: k16 block kb -> 2kb + (lane>>4)
    uint32_t loff[NOFF];
    #pragma unroll
    for (int i = 0; i < NOFF; ++i) loff[i] = lrow * T::ROWB + ((lx ^ (2 * i)) << 4);

    // ---- accumulators and B registers
    constexpr bool IACC = MODE == DOF_S8R;
    constexpr bool FOLD = MODE == DOF_S8F;
    float acc[8][2][4];
    int acci[IACC ? 8 : 1][2][4];
    float ssum[FOLD ? 8 : 1][2];                  // S8F: per-lane sum of the slab scales of rows (g, g+8) of chunk mc
    auto zero_acc = [&]() {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            #pragma unroll
            for (int h = 0; h < 2; ++h)
                #pragma unroll
                for (int k = 0; k < 4; ++k) { acc[i][h][k] = 0.f; if constexpr (IACC) acci[i][h][k] = 0; }
            if constexpr (FOLD) { ssum[i][0] = 0.f; ssum[i][1] = 0.f; }
        }
    };
    zero_acc();
    uint32_t Bc[8][NB], Bn[8][NB];

    auto decode_tile = [&](const uint8_t* trs, int kb, uint32_t (&b)[NB]) {
        const uint32_t* tp = reinterpret_cast<const uint32_t*>(trs + kb * (8 * TB) + warp * TB);
        FragB f0, f1;
        dq_dispatch<bits, cb>(tp, lane << 3, f0, f1);
        if constexpr (T::F16)
        {
            b[0] = h2u(f0[0]); b[1] = h2u(f0[1]); b[2] = h2u(f1[0]); b[3] = h2u(f1[1]);
        }
        else if constexpr (MODE == DOF_E4R)
        {
            b[0] = pack_e4m3x4(f0[0], f0[1]); b[1] = pack_e4m3x4(f1[0], f1[1]);
        }
        else
        {
            b[0] = pack_s8x4<cb>(f0[0], f0[1]); b[1] = pack_s8x4<cb>(f1[0], f1[1]);
        }
    };

    // ---- 8-bit: A fragments of one 16-row chunk (4 k32 steps)
    auto ld_frag8 = [&](int mc, uint32_t a_st, uint32_t (&a)[4][4]) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) ldsm4(a[ks], a_st + loff[ks] + mc * 2048);
    };
    // ---- one 16-row chunk of one slab (A from smem stage at a_st, B = Bc); 8-bit modes take preloaded fragments a8
    auto mma_chunk = [&](int mc, uint32_t a_st, const float* scs, uint32_t (&a)[4][4]) {
        if constexpr (T::F16)
        {
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb)
            {
                uint32_t a[4];
                ldsm4(a, a_st + loff[kb] + mc * 4096);
                mma_f16(acc[mc][0], a, Bc[kb][0], Bc[kb][1]);
                mma_f16(acc[mc][1], a, Bc[kb][2], Bc[kb][3]);
            }
        }
        else
        {
            if constexpr (T::BLK)
            {
                int pa[2][4];
                mma_s8_magic(pa[0], a[0], Bc[0][0], Bc[1][0]);
                mma_s8_magic(pa[1], a[0], Bc[0][1], Bc[1][1]);
                #pragma unroll
                for (int ks = 1; ks < 4; ++ks)
                {
                    mma_s8(pa[0], a[ks], Bc[2 * ks][0], Bc[2 * ks + 1][0]);
                    mma_s8(pa[1], a[ks], Bc[2 * ks][1], Bc[2 * ks + 1][1]);
                }
                const float s0 = scs[mc * 16 + (lane >> 2)], s1 = scs[mc * 16 + (lane >> 2) + 8];
                if constexpr (FOLD)
                {
                    ssum[mc][0] += s0; ssum[mc][1] += s1;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                    {
                        acc[mc][h][0] = fmaf(__int_as_float(pa[h][0]), s0, acc[mc][h][0]);
                        acc[mc][h][1] = fmaf(__int_as_float(pa[h][1]), s0, acc[mc][h][1]);
                        acc[mc][h][2] = fmaf(__int_as_float(pa[h][2]), s1, acc[mc][h][2]);
                        acc[mc][h][3] = fmaf(__int_as_float(pa[h][3]), s1, acc[mc][h][3]);
                    }
                }
                else
                {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                    {
                        acc[mc][h][0] = fmaf(__int_as_float(pa[h][0]) - DOF_MAGIC_F, s0, acc[mc][h][0]);
                        acc[mc][h][1] = fmaf(__int_as_float(pa[h][1]) - DOF_MAGIC_F, s0, acc[mc][h][1]);
                        acc[mc][h][2] = fmaf(__int_as_float(pa[h][2]) - DOF_MAGIC_F, s1, acc[mc][h][2]);
                        acc[mc][h][3] = fmaf(__int_as_float(pa[h][3]) - DOF_MAGIC_F, s1, acc[mc][h][3]);
                    }
                }
            }
            else if constexpr (MODE == DOF_S8R)
            {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks)
                {
                    mma_s8(acci[mc][0], a[ks], Bc[2 * ks][0], Bc[2 * ks + 1][0]);
                    mma_s8(acci[mc][1], a[ks], Bc[2 * ks][1], Bc[2 * ks + 1][1]);
                }
            }
            else
            {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks)
                {
                    mma_e4m3(acc[mc][0], a[ks], Bc[2 * ks][0], Bc[2 * ks + 1][0]);
                    mma_e4m3(acc[mc][1], a[ks], Bc[2 * ks][1], Bc[2 * ks + 1][1]);
                }
            }
        }
    };

    // ---- branch-free slab body for CH computed 16-row chunks (CH = rows rounded up to 32): the CH chunks' MMAs and the 8 tile
    //      decodes of the next slab form ONE basic block, so ptxas can fill the MMA dependency gaps with decode ALU work
    auto body = [&](auto chc, int st, int jj) {
        constexpr int CH = decltype(chc)::value;
        const uint32_t a_st = sbase + st * SB;
        const uint8_t* trs = smem + st * SB + T::ABYTES;
        const float* scs = reinterpret_cast<const float*>(smem + st * SB + T::ABYTES + TRB);
        uint32_t af[2][4][4];                     // 8-bit: chunk mc's fragments in af[mc & 1]; chunk mc+1's are loaded during mc
        if constexpr (!T::F16) ld_frag8(0, a_st, af[0]);
        #pragma unroll
        for (int mc = 0; mc < CH; ++mc)
        {
            mma_chunk(mc, a_st, scs, af[mc & 1]);
            if constexpr (!T::F16)
                if (mc + 1 < CH) ld_frag8(mc + 1, a_st, af[(mc + 1) & 1]);   // its latency hides behind this chunk's decode
            #pragma unroll
            for (int kb = (mc * 8) / CH; kb < ((mc + 1) * 8) / CH; ++kb) decode_tile(trs, kb, Bn[kb]);
#ifndef DOF_NO_FENCE
            // basic-block fence: ptxas schedules within a block, and without it hoists all of the slab's MMAs ahead of all
            // decodes (one exposed ~400-cycle ALU phase per slab). With it, each block = one chunk's MMAs + 1-4 tile decodes.
            if (jj == p.never + mc) __trap();
#endif
        }
    };
#ifdef DOF_STATS_CH
    auto chunks = [](int) { return DOF_STATS_CH; };      // SASS-statistics builds only: one body version
#else
    auto chunks = [](int rows) { const int m = (rows + 15) >> 4; return m <= 2 ? 2 : m <= 4 ? 4 : m <= 6 ? 6 : 8; };
#endif

    // ---- prologue: trellis(0) -> stage NS-1's trellis area, L(0..NS-2) -> stages 0..NS-2, decode slab 0
    {
        const ItemSm it0 = ring[0];
        set_a(it0);
        set_t(it0);
        issue_t(NS - 1, 0);
        commit();
        #pragma unroll
        for (int q = 0; q < NS - 1; ++q)
        {
            issue_a(q, q);
            issue_t(q, q + 1);
            commit();
        }
        wait_group<NS - 1>();
        __syncthreads();
        const uint8_t* trs = smem + (NS - 1) * SB + T::ABYTES;
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) decode_tile(trs, kb, Bc[kb]);
    }

    // ---- main loop over this CTA's slab sequence j (item u, slab s); loads run NS-1 slabs ahead (A) / NS slabs (trellis)
    int u = 0, s = 0;
    int ua = 0, sa = NS - 1, uta = 0, sta = NS;        // S >= NS + 2 (host check): slabs NS-1, NS are inside item 0
    int st_c = 0, st_l = NS - 1;
    int q_desc_j = S - NS - 1, q_ring_j = S - NS;
    ItemSm cur = ring[0];
    int ch = chunks(cur.rows);

    for (int j = 0; ; ++j)
    {
        if (tid == 0)
        {
            if (j == q_desc_j) describe(q_item, q_valid, q_row0, q_rows, q_ntile, q_g, q_trp);
            if (j == q_ring_j)
            {
                put(q_u, q_valid, q_row0, q_rows, q_ntile, q_g, q_trp);
                ++q_u;
                q_item = atomicAdd(p.ctr, 1);
                q_desc_j += S; q_ring_j += S;
            }
        }
        wait_group<NS - 2>();
        __syncthreads();

        // L(j+NS-1): A (+ scales) of slab j+NS-1 and the trellis of slab j+NS
        if (sa == 0) set_a(ring[ua & 3]);
        if (sta == 0) set_t(ring[uta & 3]);
        issue_a(st_l, sa);
        issue_t(st_l, sta);
        commit();
        if (++sa == S) { sa = 0; ++ua; }
        if (++sta == S) { sta = 0; ++uta; }

        const bool last_slab = s == S - 1;
        float rs_a[8], rs_b[8];
        if constexpr (MODE == DOF_S8R || MODE == DOF_E4R)
        {
            if (last_slab)     // per-row scales for the epilogue, loaded before this slab's MMAs
            {
                const float* As = (cur.g ? p.As[1] : p.As[0]) + cur.row0;
                #pragma unroll
                for (int mc = 0; mc < 8; ++mc)
                {
                    const int ra = mc * 16 + (lane >> 2), rb = ra + 8;
                    rs_a[mc] = ra < cur.rows ? As[ra] : 0.f;
                    rs_b[mc] = rb < cur.rows ? As[rb] : 0.f;
                }
            }
        }

        switch (ch)
        {
            case 2: body(std::integral_constant<int, 2>{}, st_c, j); break;
            case 4: body(std::integral_constant<int, 4>{}, st_c, j); break;
            case 6: body(std::integral_constant<int, 6>{}, st_c, j); break;
            default: body(std::integral_constant<int, 8>{}, st_c, j); break;
        }

        if (last_slab)
        {
            half* C = (half*) (cur.g ? p.C[1] : p.C[0]);
            const int col = cur.ntile * 128 + warp * 16 + 2 * (lane & 3);
            #pragma unroll
            for (int mc = 0; mc < 8; ++mc)
            {
                const int ra = mc * 16 + (lane >> 2), rb = ra + 8;
                if (ra < cur.rows)    // rb >= ra: nothing to do for this chunk otherwise
                {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                    {
                        float v0, v1, v2, v3;
                        if constexpr (MODE == DOF_S8R)
                        {
                            const float sa_ = rs_a[mc] * p.wscale, sb_ = rs_b[mc] * p.wscale;
                            v0 = (float) acci[mc][h][0] * sa_; v1 = (float) acci[mc][h][1] * sa_;
                            v2 = (float) acci[mc][h][2] * sb_; v3 = (float) acci[mc][h][3] * sb_;
                        }
                        else if constexpr (MODE == DOF_E4R)
                        {
                            v0 = acc[mc][h][0] * rs_a[mc]; v1 = acc[mc][h][1] * rs_a[mc];
                            v2 = acc[mc][h][2] * rs_b[mc]; v3 = acc[mc][h][3] * rs_b[mc];
                        }
                        else if constexpr (MODE == DOF_S8B)
                        {
                            v0 = acc[mc][h][0] * p.wscale; v1 = acc[mc][h][1] * p.wscale;
                            v2 = acc[mc][h][2] * p.wscale; v3 = acc[mc][h][3] * p.wscale;
                        }
                        else if constexpr (FOLD)
                        {
                            const float ca = DOF_MAGIC_F * ssum[mc][0], cb_ = DOF_MAGIC_F * ssum[mc][1];
                            v0 = (acc[mc][h][0] - ca) * p.wscale; v1 = (acc[mc][h][1] - ca) * p.wscale;
                            v2 = (acc[mc][h][2] - cb_) * p.wscale; v3 = (acc[mc][h][3] - cb_) * p.wscale;
                        }
                        else
                        {
                            v0 = acc[mc][h][0]; v1 = acc[mc][h][1]; v2 = acc[mc][h][2]; v3 = acc[mc][h][3];
                        }
                        *reinterpret_cast<half2*>(C + (size_t) (cur.row0 + ra) * p.N + col + h * 8) = __floats2half2_rn(v0, v1);
                        if (rb < cur.rows) *reinterpret_cast<half2*>(C + (size_t) (cur.row0 + rb) * p.N + col + h * 8) = __floats2half2_rn(v2, v3);
                    }
                }
            }
            zero_acc();
            const ItemSm nxt = ring[(u + 1) & 3];
            if (!nxt.valid) break;
            ++u; s = 0;
            cur = nxt;
            ch = chunks(cur.rows);
        }
        else ++s;

        #pragma unroll
        for (int kb = 0; kb < 8; ++kb)
            #pragma unroll
            for (int i = 0; i < NB; ++i) Bc[kb][i] = Bn[kb][i];
        if (++st_c == NS) st_c = 0;
        if (++st_l == NS) st_l = 0;
    }
    wait_group<0>();   // nothing should be in flight (all later slabs belonged to invalid items); keep the exit clean
}

// ------------------------------------------------------------------------------------------------------------------------------
// activation quantization (8-bit modes), fused into the gather (+input Hadamard) and act (+down pre-Hadamard) stages
// ------------------------------------------------------------------------------------------------------------------------------
// one 128-segment, lane t holds k = 4t..4t+3 (already scaled by 1/scale): store in the permuted slot order of the GEMM
template <bool I8>
__device__ __forceinline__ void qstore128(float f0, float f1, float f2, float f3, uint8_t* __restrict__ seg)
{
    const int t = threadIdx.x & 31;
    const int kk = 4 * (t & 7), hf = kk >> 4, k16 = kk & 15, h8 = k16 >> 3, rem = k16 & 7;
    const int pos = (t >> 3) * 32 + hf * 16 + 4 * (rem >> 1) + 2 * h8;   // slots of k, k+1; k+2, k+3 go to pos + 4
    uint16_t lo, hi;
    if constexpr (I8)
    {
        auto q = [](float f) { return (uint32_t) (max(-127, min(127, __float2int_rn(f))) & 0xff); };
        lo = (uint16_t) (q(f0) | (q(f1) << 8));
        hi = (uint16_t) (q(f2) | (q(f3) << 8));
    }
    else
    {
        const half2 a = __floats2half2_rn(f0, f1), b = __floats2half2_rn(f2, f3);
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(h2u(a)));
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(h2u(b)));
    }
    *reinterpret_cast<uint16_t*>(seg + pos) = lo;
    *reinterpret_cast<uint16_t*>(seg + pos + 4) = hi;
}
__device__ __forceinline__ float amax4(float a, float b, float c, float d) { return fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d))); }
__device__ __forceinline__ float wmax(float m)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    return m;
}

// x[tok] * suh -> 128-Hadamard / sqrt(128), rounded to fp16 exactly like the fp16 path, returned as 4 floats (lane t: k = 4t..4t+3)
__device__ __forceinline__ void had_in(const half* __restrict__ in, const half* __restrict__ scale, float (&o)[4])
{
    const int t = threadIdx.x & 31;
    half4 v = ((const half4*) in)[t];
    const half4 sc = ((const half4*) scale)[t];
    v.x = __hmul2(v.x, sc.x); v.y = __hmul2(v.y, sc.y);
    const float v0 = __low2float(v.x), v1 = __high2float(v.x), v2 = __low2float(v.y), v3 = __high2float(v.y);
    const float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
    shuffle_had_f4x32(h0, h1, h2, h3, t);
    const half2 a = __floats2half2_rn(h0 * DOF_HSCALE, h1 * DOF_HSCALE), b = __floats2half2_rn(h2 * DOF_HSCALE, h3 * DOF_HSCALE);
    o[0] = __low2float(a); o[1] = __high2float(a); o[2] = __low2float(b); o[3] = __high2float(b);
}

// SiLU(gate) * up (clamped) * suh_d -> 128-Hadamard (same math as had_hf_r_128_guad_inner)
__device__ __forceinline__ void guad_val(const half* __restrict__ ig, const half* __restrict__ iu, const half* __restrict__ psg,
                                         const half* __restrict__ psu, const half* __restrict__ psd, float act_limit, int act_fn, float (&o)[4])
{
    const int t = threadIdx.x & 31;
    auto had = [&](half4& v, float rs) {
        const float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
        const float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
        const float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        shuffle_had_f4x32(h0, h1, h2, h3, t);
        v.x = __floats2half2_rn(h0 * rs, h1 * rs);
        v.y = __floats2half2_rn(h2 * rs, h3 * rs);
    };
    auto silu = [](const half2& x) {
        const half2 one = __float2half2_rn(1.0f);
        const half2 e = h2exp(__hneg2(x));
        return __hmul2(x, h2rcp(__hadd2(one, e)));
    };
    half4 vg = {};
    half4 vu = ((const half4*) iu)[t];
    had(vu, DOF_HSCALE);
    const half4 su = ((const half4*) psu)[t];
    vu.x = __hmul2(vu.x, su.x); vu.y = __hmul2(vu.y, su.y);
    if (act_fn != ACT_RELU2_NOGATE)
    {
        vg = ((const half4*) ig)[t];
        had(vg, DOF_HSCALE);
        const half4 sg = ((const half4*) psg)[t];
        vg.x = __hmul2(vg.x, sg.x); vg.y = __hmul2(vg.y, sg.y);
    }
    if (act_fn == ACT_SILU) { vg.x = silu(vg.x); vg.y = silu(vg.y); }
    else if (act_fn == ACT_RELU2_NOGATE) { vg.x = __hmax2(vu.x, __float2half2_rn(0.0f)); vg.y = __hmax2(vu.y, __float2half2_rn(0.0f)); }
    if (act_limit != 0.0f)
    {
        vu.x = __hmax2(vu.x, __float2half2_rn(-act_limit)); vu.y = __hmax2(vu.y, __float2half2_rn(-act_limit));
        vu.x = __hmin2(vu.x, __float2half2_rn(act_limit));  vu.y = __hmin2(vu.y, __float2half2_rn(act_limit));
        vg.x = __hmin2(vg.x, __float2half2_rn(act_limit));  vg.y = __hmin2(vg.y, __float2half2_rn(act_limit));
    }
    vg.x = __hmul2(vg.x, vu.x); vg.y = __hmul2(vg.y, vu.y);
    const half4 sd = ((const half4*) psd)[t];
    vg.x = __hmul2(vg.x, sd.x); vg.y = __hmul2(vg.y, sd.y);
    had(vg, DOF_HSCALE);
    o[0] = __low2float(vg.x); o[1] = __high2float(vg.x); o[2] = __low2float(vg.y); o[3] = __high2float(vg.y);
}

// per-ROW scales (S8R, E4R): one CTA (8 warps) per row; warp w owns segments w, w+8, ... (<= 8 each: hidden <= 8192)
template <bool I8>
__global__ void __launch_bounds__(256) k_gather_row(const half* __restrict__ x, const int64_t* __restrict__ tok, const int* __restrict__ row_exp,
    const int64_t* __restrict__ suh_g, const int64_t* __restrict__ suh_u, uint8_t* __restrict__ xg, uint8_t* __restrict__ xu,
    float* __restrict__ sg, float* __restrict__ su, int hidden, bool gated)
{
    constexpr float QM = I8 ? 127.f : 448.f;
    __shared__ float red[2][8];
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nseg = hidden >> 7;
    const int e = row_exp[r];
    if (e < 0) return;
    const half* in = x + tok[r] * hidden;
    const half* sgp = (const half*) suh_g[e];
    const half* sup = (const half*) suh_u[e];
    float vg[8][4], vu[8][4], mg = 0.f, mu = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        const int off = warp + 8 * i;
        if (off < nseg)
        {
            if (gated) { had_in(in + off * 128, sgp + off * 128, vg[i]); mg = fmaxf(mg, amax4(vg[i][0], vg[i][1], vg[i][2], vg[i][3])); }
            had_in(in + off * 128, sup + off * 128, vu[i]); mu = fmaxf(mu, amax4(vu[i][0], vu[i][1], vu[i][2], vu[i][3]));
        }
    }
    mg = wmax(mg); mu = wmax(mu);
    if (lane == 0) { red[0][warp] = mg; red[1][warp] = mu; }
    __syncthreads();
    mg = 0.f; mu = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { mg = fmaxf(mg, red[0][w]); mu = fmaxf(mu, red[1][w]); }
    const float scg = mg > 0.f ? mg / QM : 1.f, scu = mu > 0.f ? mu / QM : 1.f;
    const float ig = 1.f / scg, iu = 1.f / scu;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        const int off = warp + 8 * i;
        if (off < nseg)
        {
            if (gated) qstore128<I8>(vg[i][0] * ig, vg[i][1] * ig, vg[i][2] * ig, vg[i][3] * ig, xg + (size_t) r * hidden + off * 128);
            qstore128<I8>(vu[i][0] * iu, vu[i][1] * iu, vu[i][2] * iu, vu[i][3] * iu, xu + (size_t) r * hidden + off * 128);
        }
    }
    if (threadIdx.x == 0) { if (gated) sg[r] = scg; su[r] = scu; }
}

// per-SLAB scales (S8B): one warp per (row, 128-segment), scale at [segment][row]
__global__ void k_gather_blk(const half* __restrict__ x, const int64_t* __restrict__ tok, const int* __restrict__ row_exp,
    const int64_t* __restrict__ suh_g, const int64_t* __restrict__ suh_u, uint8_t* __restrict__ xg, uint8_t* __restrict__ xu,
    float* __restrict__ sg, float* __restrict__ su, int R, int hidden, bool gated)
{
    const int nseg = hidden >> 7;
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w >= R * nseg) return;
    const int r = w / nseg, off = w - r * nseg, e = row_exp[r];
    if (e < 0) return;
    const half* in = x + tok[r] * hidden + off * 128;
    float v[4];
    if (gated)
    {
        had_in(in, (const half*) suh_g[e] + off * 128, v);
        const float m = wmax(amax4(v[0], v[1], v[2], v[3]));
        const float sc = m > 0.f ? m / 127.f : 1.f, is = 1.f / sc;
        qstore128<true>(v[0] * is, v[1] * is, v[2] * is, v[3] * is, xg + (size_t) r * hidden + off * 128);
        if ((threadIdx.x & 31) == 0) sg[(size_t) off * R + r] = sc;
    }
    had_in(in, (const half*) suh_u[e] + off * 128, v);
    const float m = wmax(amax4(v[0], v[1], v[2], v[3]));
    const float sc = m > 0.f ? m / 127.f : 1.f, is = 1.f / sc;
    qstore128<true>(v[0] * is, v[1] * is, v[2] * is, v[3] * is, xu + (size_t) r * hidden + off * 128);
    if ((threadIdx.x & 31) == 0) su[(size_t) off * R + r] = sc;
}

// act stage, per-ROW scales: one CTA per row, one warp per 128-segment of the intermediate (<= 32 segments)
template <bool I8>
__global__ void k_guad_row(const half* __restrict__ cg, const half* __restrict__ cu, uint8_t* __restrict__ cd, float* __restrict__ sd,
    const int* __restrict__ row_exp, const int64_t* __restrict__ svh_g, const int64_t* __restrict__ svh_u, const int64_t* __restrict__ suh_d,
    int inter, float act_limit, int act_fn)
{
    constexpr float QM = I8 ? 127.f : 448.f;
    __shared__ float red[32];
    const int r = blockIdx.x, off = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int e = row_exp[r];
    if (e < 0) return;
    const size_t o = (size_t) r * inter + off * 128;
    float v[4];
    guad_val(cg + o, cu + o, (const half*) svh_g[e] + off * 128, (const half*) svh_u[e] + off * 128,
             (const half*) suh_d[e] + off * 128, act_limit, act_fn, v);
    const float m0 = wmax(amax4(v[0], v[1], v[2], v[3]));
    if (lane == 0) red[off] = m0;
    __syncthreads();
    float m = 0.f;
    for (int i = 0; i < nw; ++i) m = fmaxf(m, red[i]);
    const float sc = m > 0.f ? m / QM : 1.f, is = 1.f / sc;
    qstore128<I8>(v[0] * is, v[1] * is, v[2] * is, v[3] * is, cd + o);
    if (threadIdx.x == 0) sd[r] = sc;
}

// act stage, per-SLAB scales (S8B): one warp per (row, segment), scale at [segment][row]
__global__ void k_guad_blk(const half* __restrict__ cg, const half* __restrict__ cu, uint8_t* __restrict__ cd, float* __restrict__ sd,
    const int* __restrict__ row_exp, const int64_t* __restrict__ svh_g, const int64_t* __restrict__ svh_u, const int64_t* __restrict__ suh_d,
    int R, int inter, float act_limit, int act_fn)
{
    const int nseg = inter >> 7;
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w >= R * nseg) return;
    const int r = w / nseg, off = w - r * nseg, e = row_exp[r];
    if (e < 0) return;
    const size_t o = (size_t) r * inter + off * 128;
    float v[4];
    guad_val(cg + o, cu + o, (const half*) svh_g[e] + off * 128, (const half*) svh_u[e] + off * 128,
             (const half*) suh_d[e] + off * 128, act_limit, act_fn, v);
    const float m = wmax(amax4(v[0], v[1], v[2], v[3]));
    const float sc = m > 0.f ? m / 127.f : 1.f, is = 1.f / sc;
    qstore128<true>(v[0] * is, v[1] * is, v[2] * is, v[3] * is, cd + o);
    if ((threadIdx.x & 31) == 0) sd[(size_t) off * R + r] = sc;
}

// plain row quantization (unit test / bench: A already in the rotated domain)
template <bool I8, bool BLK>
__global__ void k_quant_plain(const half* __restrict__ A, uint8_t* __restrict__ q, float* __restrict__ s, int R, int K)
{
    constexpr float QM = I8 ? 127.f : 448.f;
    const int nseg = K >> 7, lane = threadIdx.x & 31;
    if constexpr (BLK)
    {
        const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        if (w >= R * nseg) return;
        const int r = w / nseg, off = w - r * nseg;
        const half4 h = ((const half4*) (A + (size_t) r * K + off * 128))[lane];
        float v[4] = {__low2float(h.x), __high2float(h.x), __low2float(h.y), __high2float(h.y)};
        const float m = wmax(amax4(v[0], v[1], v[2], v[3]));
        const float sc = m > 0.f ? m / QM : 1.f, is = 1.f / sc;
        qstore128<I8>(v[0] * is, v[1] * is, v[2] * is, v[3] * is, q + (size_t) r * K + off * 128);
        if (lane == 0) s[(size_t) off * R + r] = sc;
    }
    else
    {
        __shared__ float red[8];
        const int r = blockIdx.x, warp = threadIdx.x >> 5;
        float m = 0.f;
        for (int off = warp; off < nseg; off += 8)
        {
            const half4 h = ((const half4*) (A + (size_t) r * K + off * 128))[lane];
            m = fmaxf(m, amax4(__low2float(h.x), __high2float(h.x), __low2float(h.y), __high2float(h.y)));
        }
        m = wmax(m);
        if (lane == 0) red[warp] = m;
        __syncthreads();
        m = 0.f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, red[w]);
        const float sc = m > 0.f ? m / QM : 1.f, is = 1.f / sc;
        for (int off = warp; off < nseg; off += 8)
        {
            const half4 h = ((const half4*) (A + (size_t) r * K + off * 128))[lane];
            qstore128<I8>(__low2float(h.x) * is, __high2float(h.x) * is, __low2float(h.y) * is, __high2float(h.y) * is,
                          q + (size_t) r * K + off * 128);
        }
        if (threadIdx.x == 0) s[r] = sc;
    }
}

// fp16 pipeline stages (F16 mode), identical to xmoe_do
__global__ void k_gather_had(const half* __restrict__ x, const int64_t* __restrict__ tok, const int* __restrict__ row_exp,
                             const int64_t* __restrict__ suh_g, const int64_t* __restrict__ suh_u, half* __restrict__ xg,
                             half* __restrict__ xu, int R, int hidden, bool gated)
{
    const int wpt = hidden / 128;
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (w >= R * wpt) return;
    const int r = w / wpt, off = w % wpt, e = row_exp[r];
    if (e < 0) return;
    const half* in = x + tok[r] * hidden + off * 128;
    if (gated) had_hf_r_128_inner<true, false>(in, xg + (size_t)r * hidden + off * 128, (const half*) suh_g[e] + off * 128, DOF_HSCALE);
    had_hf_r_128_inner<true, false>(in, xu + (size_t)r * hidden + off * 128, (const half*) suh_u[e] + off * 128, DOF_HSCALE);
}
__global__ void k_guad(half* __restrict__ cg, const half* __restrict__ cu, const int* __restrict__ row_exp,
                       const int64_t* __restrict__ svh_g, const int64_t* __restrict__ svh_u, const int64_t* __restrict__ suh_d,
                       int R, int inter, float act_limit, int act_fn)
{
    const int wpt = inter / 128;
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (w >= R * wpt) return;
    const int r = w / wpt, off = w % wpt, e = row_exp[r];
    if (e < 0) return;
    const size_t o = (size_t)r * inter + off * 128;
    had_hf_r_128_guad_inner(cg + o, cu + o, cg + o, (const half*) svh_g[e] + off * 128, (const half*) svh_u[e] + off * 128,
                            (const half*) suh_d[e] + off * 128, DOF_HSCALE, act_limit, act_fn);
}
__global__ void k_d_out(const half* __restrict__ d, float* __restrict__ out, const int64_t* __restrict__ tok,
                        const half* __restrict__ wts, const int* __restrict__ row_exp, const int64_t* __restrict__ svh_d,
                        int R, int hidden)
{
    const int wpt = hidden / 128;
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (w >= R * wpt) return;
    const int r = w / wpt, off = w % wpt, e = row_exp[r];
    if (e < 0) return;
    had_hf_r_128_d_inner(d + (size_t)r * hidden + off * 128, out + tok[r] * hidden + off * 128,
                         (const half*) svh_d[e] + off * 128, DOF_HSCALE * __half2float(wts[r]));
}

}  // namespace dof

// ================================================================================================================================
// host side (capture-safe Hyperflare port: zero torch::empty / index_select / static cudaMalloc; caller-owned scratch + counter)
// ================================================================================================================================
extern void xmoe_do_build_jobs_on_stream(
    const int64_t* counts, int E, int hot_rows, int capacity,
    int* row0, int* rows, int* jexp,
    const int64_t* g_tr, const int64_t* u_tr, const int64_t* d_tr,
    int64_t* jg, int64_t* ju, int64_t* jd,
    int* overflow, int* num_jobs, cudaStream_t stream);

namespace dof_host {
using namespace dof;

static int dof_sms(int dev)
{
    static int sms[64] = {0};
    if (!sms[dev]) cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
    return sms[dev];
}

template <int MODE, int bits, int cb, int NS, int MINB>
static void launch_t(const GemmArgs& a, int dev, cudaStream_t st)
{
    constexpr int smem = NS * stage_bytes<MODE, bits>() + 4 * (int) sizeof(ItemSm);
    auto k = dof_gemm_kernel<MODE, bits, cb, NS, MINB>;
    static bool attr_done[64] = {false};
    if (!attr_done[dev])
    {
        TORCH_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "dof: smem attribute");
        attr_done[dev] = true;
    }
    const int total = a.G * a.J * (a.N / 128);
    const int grid = std::min(total, dof_sms(dev) * MINB);
    if (grid <= 0) return;
    k<<<grid, 256, smem, st>>>(a);
}

template <int MODE, int bits, int cb>
static void launch_v(const GemmArgs& a, int variant, int dev, cudaStream_t st)
{
    constexpr int SB = stage_bytes<MODE, bits>();
    if constexpr (3 * SB + 128 <= 99 * 1024)
        if (variant == 1) { launch_t<MODE, bits, cb, 3, 1>(a, dev, st); return; }
    launch_t<MODE, bits, cb, 2, 1>(a, dev, st);
}

template <int MODE>
static void launch_m(const GemmArgs& a, int bits, int cb, int variant, int dev, cudaStream_t st)
{
    if (bits == 3 && cb == 2) launch_v<MODE, 3, 2>(a, variant, dev, st);
    else if (bits == 3 && cb == 1) launch_v<MODE, 3, 1>(a, 0, dev, st);
    else if (bits == 2 && cb == 1) launch_v<MODE, 2, 1>(a, 0, dev, st);
    else TORCH_CHECK(false, "dof: unsupported bits/cb ", bits, "/", cb);
}

static float dof_wscale(int mode, int cb)
{
    if (mode == DOF_S8B || mode == DOF_S8R || mode == DOF_S8F) return cb == 2 ? DOF_WS_MUL1 : DOF_WS_MCG;
    return 1.f;
}

static void dof_launch(int mode, GemmArgs a, int bits, int cb, int variant, int dev, cudaStream_t st)
{
    TORCH_CHECK(a.K % 128 == 0 && a.N % 128 == 0, "dof: K, N must be multiples of 128");
    TORCH_CHECK(a.K / 128 >= 5, "dof: K too small for the pipeline (K >= 640: slabs >= stages + 2)");
    if (a.J == 0) return;
    a.wscale = dof_wscale(mode, cb);
    a.never = 0x3fffffff;
    switch (mode)
    {
#if DOF_HAS_MODE(DOF_F16)
        case DOF_F16: launch_m<DOF_F16>(a, bits, cb, variant, dev, st); break;
#endif
#if DOF_HAS_MODE(DOF_S8B)
        case DOF_S8B: launch_m<DOF_S8B>(a, bits, cb, variant, dev, st); break;
#endif
#if DOF_HAS_MODE(DOF_S8R)
        case DOF_S8R: launch_m<DOF_S8R>(a, bits, cb, variant, dev, st); break;
#endif
#if DOF_HAS_MODE(DOF_E4R)
        case DOF_E4R: launch_m<DOF_E4R>(a, bits, cb, variant, dev, st); break;
#endif
#if DOF_HAS_MODE(DOF_S8F)
        case DOF_S8F: launch_m<DOF_S8F>(a, bits, cb, variant, dev, st); break;
#endif
        default: TORCH_CHECK(false, "dof: mode ", mode, " not compiled into this module");
    }
}

static int env_int(const char* name, int dflt)
{
    const char* v = std::getenv(name);
    return (v && *v) ? std::atoi(v) : dflt;
}
static int default_mode() { static int m = env_int("EXL3_DOF_MODE", DOF_DEFAULT_MODE); return m; }
static int default_variant() { static int v = env_int("EXL3_DOF_VARIANT", DOF_DEFAULT_VARIANT); return v; }

}  // namespace dof_host

// Capture-safe INT8/F16 decode-once MoE pipeline:
//   - job_i32 [3, J] int32, job_ptr [3, J] int64, job_meta [2] int32 ([0]=overflow, [1]=num_jobs): built on-device
//     by xmoe_do_build_jobs_on_stream (no index_select, no host sync).
//   - sc [>= R * (2*(hidden/128) + (inter/128))] fp32: pre-allocated activation scale scratch (no torch::empty).
//   - ctr [>= 2] int32: caller-owned persistent work counters (slot 0 = gate+up, slot 1 = down), zeroed via
//     cudaMemsetAsync on the launch stream (no extension-owned static cudaMalloc).
//   - Cold rows (row_exp[r] < 0) are skipped in every elementwise kernel and omitted from the job list.
void xmoe_do_i8_moe(
    at::Tensor x, at::Tensor out, at::Tensor tok, at::Tensor wts, at::Tensor row_exp, at::Tensor counts,
    int64_t hot_rows, at::Tensor job_i32, at::Tensor job_ptr, at::Tensor job_meta,
    at::Tensor g_tr, at::Tensor g_suh, at::Tensor g_svh,
    at::Tensor u_tr, at::Tensor u_suh, at::Tensor u_svh,
    at::Tensor d_tr, at::Tensor d_suh, at::Tensor d_svh,
    at::Tensor xg, at::Tensor xu, at::Tensor cg, at::Tensor cu,
    at::Tensor sc, at::Tensor ctr,
    int64_t bits, int64_t cb, double act_limit, int64_t act_fn, int64_t mode_in, int64_t variant_in)
{
    using namespace dof;
    using namespace dof_host;
    const at::cuda::OptionalCUDAGuard guard(device_of(x));
    auto st = at::cuda::getCurrentCUDAStream().stream();
    const int dev = x.get_device();
    const int R = tok.size(0), hidden = x.size(1), inter = cg.size(1), E = g_tr.size(0), J = job_i32.size(1);
    TORCH_CHECK(x.dtype() == torch::kHalf && out.dtype() == torch::kFloat && wts.dtype() == torch::kHalf,
                "xmoe_do_i8: x fp16, out fp32, wts fp16");
    TORCH_CHECK(tok.dtype() == torch::kLong && row_exp.dtype() == torch::kInt && counts.dtype() == torch::kLong,
                "xmoe_do_i8: tok int64, row_exp int32, counts int64");
    TORCH_CHECK(job_i32.dtype() == torch::kInt && job_ptr.dtype() == torch::kLong
                && job_i32.size(0) == 3 && job_ptr.size(0) == 3 && job_ptr.size(1) == J,
                "xmoe_do_i8: job tables must be int32 [3, J] and int64 [3, J]");
    TORCH_CHECK(job_meta.dtype() == torch::kInt && job_meta.numel() >= 2,
                "xmoe_do_i8: job_meta must be int32 [>= 2] (overflow, num_jobs)");
    TORCH_CHECK(ctr.dtype() == torch::kInt && ctr.numel() >= 2,
                "xmoe_do_i8: ctr must be caller-owned int32 [>= 2]");
    TORCH_CHECK(counts.size(0) >= E && row_exp.size(0) == R && wts.size(0) == R,
                "xmoe_do_i8: counts/row_exp/wts size mismatch");
    TORCH_CHECK(xg.size(0) >= R && xu.size(0) >= R && cg.size(0) >= R && cu.size(0) >= R
                && xg.size(1) == hidden && xu.size(1) == hidden && cg.size(1) == inter && cu.size(1) == inter,
                "xmoe_do_i8: scratch too small");
    TORCH_CHECK(J >= (R + 128 - 1) / 128 + E, "xmoe_do_i8: job capacity below ceil(R / 128) + E");
    TORCH_CHECK(hidden % 128 == 0 && inter % 128 == 0 && hidden <= 8192 && inter <= 4096,
                "xmoe_do_i8: unsupported hidden/intermediate size");
    if (R == 0) return;

    const int mode = mode_in >= 0 ? (int) mode_in : default_mode();
    const int variant = variant_in >= 0 ? (int) variant_in : default_variant();
    const bool gated = act_fn != MOE_ACT_RELU2_NOGATE;
    const int T = 256;
    auto blocks = [&](long long warps) { return (int) ((warps * 32 + T - 1) / T); };
    const int hs = hidden / 128, is = inter / 128;

    int* row0 = job_i32.data_ptr<int>();
    int* rows = row0 + J;
    int* jexp = rows + J;
    int64_t* jg = job_ptr.data_ptr<int64_t>();
    int64_t* ju = jg + J;
    int64_t* jd = ju + J;
    int* overflow = job_meta.data_ptr<int>();
    int* num_jobs = overflow + 1;
    int* ctr_ptr = ctr.data_ptr<int>();

    cudaMemsetAsync(ctr_ptr, 0, 2 * sizeof(int), st);
    xmoe_do_build_jobs_on_stream(
        counts.data_ptr<int64_t>(), E, (int) hot_rows, J, row0, rows, jexp,
        g_tr.data_ptr<int64_t>(), u_tr.data_ptr<int64_t>(), d_tr.data_ptr<int64_t>(),
        jg, ju, jd, overflow, num_jobs, st);

    GemmArgs gu = {};
    gu.job_row0 = row0;
    gu.job_rows = rows;
    gu.J = J;
    gu.K = hidden;
    gu.N = inter;
    gu.R = R;
    gu.num_jobs = num_jobs;
    gu.ctr = ctr_ptr;

    GemmArgs gd = gu;
    gd.K = inter;
    gd.N = hidden;
    gd.G = 1;
    gd.ctr = ctr_ptr + 1;

    if (mode == DOF_F16)
    {
        k_gather_had<<<blocks((long long) R * hs), T, 0, st>>>(
            (const half*) x.data_ptr(), tok.data_ptr<int64_t>(), row_exp.data_ptr<int>(),
            g_suh.data_ptr<int64_t>(), u_suh.data_ptr<int64_t>(),
            (half*) xg.data_ptr(), (half*) xu.data_ptr(), R, hidden, gated);
        int G = 0;
        if (gated) { gu.A[G] = xg.data_ptr(); gu.C[G] = cg.data_ptr(); gu.tr[G] = jg; ++G; }
        gu.A[G] = xu.data_ptr(); gu.C[G] = cu.data_ptr(); gu.tr[G] = ju; ++G;
        gu.G = G;
        dof_launch(mode, gu, (int) bits, (int) cb, variant, dev, st);
        k_guad<<<blocks((long long) R * is), T, 0, st>>>(
            (half*) cg.data_ptr(), (const half*) cu.data_ptr(), row_exp.data_ptr<int>(),
            g_svh.data_ptr<int64_t>(), u_svh.data_ptr<int64_t>(), d_suh.data_ptr<int64_t>(),
            R, inter, (float) act_limit, (int) act_fn);
        gd.A[0] = cg.data_ptr(); gd.C[0] = xg.data_ptr(); gd.tr[0] = jd;
        dof_launch(mode, gd, (int) bits, (int) cb, variant, dev, st);
    }
    else
    {
        const bool blk = mode == DOF_S8B || mode == DOF_S8F;
        const int64_t need_sc = blk ? (int64_t) R * (2 * hs + is) : (int64_t) 3 * R;
        TORCH_CHECK(sc.dtype() == torch::kFloat && sc.numel() >= need_sc,
                    "xmoe_do_i8: pre-allocated FP32 sc scratch too small (need ", need_sc, " floats)");
        float* sg = sc.data_ptr<float>();
        float* su = sg + (blk ? (size_t) R * hs : (size_t) R);
        float* sd = su + (blk ? (size_t) R * hs : (size_t) R);
        uint8_t* xg8 = (uint8_t*) xu.data_ptr();
        uint8_t* xu8 = xg8 + (size_t) R * hidden;
        uint8_t* cd8 = xg8;
        TORCH_CHECK(xu.numel() * 2 >= (int64_t) 2 * R * hidden,
                    "xmoe_do_i8: xu scratch too small for the 8-bit operands");
        if (blk)
            k_gather_blk<<<blocks((long long) R * hs), T, 0, st>>>(
                (const half*) x.data_ptr(), tok.data_ptr<int64_t>(), row_exp.data_ptr<int>(),
                g_suh.data_ptr<int64_t>(), u_suh.data_ptr<int64_t>(),
                xg8, xu8, sg, su, R, hidden, gated);
        else if (mode == DOF_S8R)
            k_gather_row<true><<<R, 256, 0, st>>>(
                (const half*) x.data_ptr(), tok.data_ptr<int64_t>(), row_exp.data_ptr<int>(),
                g_suh.data_ptr<int64_t>(), u_suh.data_ptr<int64_t>(),
                xg8, xu8, sg, su, hidden, gated);
        else
            k_gather_row<false><<<R, 256, 0, st>>>(
                (const half*) x.data_ptr(), tok.data_ptr<int64_t>(), row_exp.data_ptr<int>(),
                g_suh.data_ptr<int64_t>(), u_suh.data_ptr<int64_t>(),
                xg8, xu8, sg, su, hidden, gated);
        int G = 0;
        if (gated) { gu.A[G] = xg8; gu.As[G] = sg; gu.C[G] = cg.data_ptr(); gu.tr[G] = jg; ++G; }
        gu.A[G] = xu8; gu.As[G] = su; gu.C[G] = cu.data_ptr(); gu.tr[G] = ju; ++G;
        gu.G = G;
        dof_launch(mode, gu, (int) bits, (int) cb, variant, dev, st);
        if (blk)
            k_guad_blk<<<blocks((long long) R * is), T, 0, st>>>(
                (const half*) cg.data_ptr(), (const half*) cu.data_ptr(), cd8, sd,
                row_exp.data_ptr<int>(), g_svh.data_ptr<int64_t>(), u_svh.data_ptr<int64_t>(),
                d_suh.data_ptr<int64_t>(), R, inter, (float) act_limit, (int) act_fn);
        else if (mode == DOF_S8R)
            k_guad_row<true><<<R, 32 * is, 0, st>>>(
                (const half*) cg.data_ptr(), (const half*) cu.data_ptr(), cd8, sd,
                row_exp.data_ptr<int>(), g_svh.data_ptr<int64_t>(), u_svh.data_ptr<int64_t>(),
                d_suh.data_ptr<int64_t>(), inter, (float) act_limit, (int) act_fn);
        else
            k_guad_row<false><<<R, 32 * is, 0, st>>>(
                (const half*) cg.data_ptr(), (const half*) cu.data_ptr(), cd8, sd,
                row_exp.data_ptr<int>(), g_svh.data_ptr<int64_t>(), u_svh.data_ptr<int64_t>(),
                d_suh.data_ptr<int64_t>(), inter, (float) act_limit, (int) act_fn);
        gd.A[0] = cd8; gd.As[0] = sd; gd.C[0] = xg.data_ptr(); gd.tr[0] = jd;
        dof_launch(mode, gd, (int) bits, (int) cb, variant, dev, st);
    }
    k_d_out<<<blocks((long long) R * hs), T, (T / 32) * 128 * sizeof(float), st>>>(
        (const half*) xg.data_ptr(), out.data_ptr<float>(),
        tok.data_ptr<int64_t>(), (const half*) wts.data_ptr(), row_exp.data_ptr<int>(),
        d_svh.data_ptr<int64_t>(), R, hidden);
    cuda_check(cudaPeekAtLastError());
}

std::string xmoe_do_i8_info()
{
    return std::string("xmoe_do_i8: default mode ") + std::to_string(dof_host::default_mode())
           + " (0 F16, 1 S8B, 2 S8R, 3 E4R, 4 S8F), variant " + std::to_string(dof_host::default_variant())
           + ", capture-safe (zero alloc, cold-row skip)";
}
