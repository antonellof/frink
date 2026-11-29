#pragma once
// Enough of the CUDA execution model to run an UNMODIFIED `__global__`
// body on a host CPU: one std::thread per CUDA thread, a counting
// barrier standing in for `__syncthreads()`, and one block at a time so
// that `__shared__` -> function-`static` is a faithful stand-in.
//
// This exists because frink's CUDA kernels are written in an
// environment with no NVIDIA GPU. It does NOT emulate a GPU: no warp
// scheduling, no memory model, no coalescing, no races. It checks
// exactly one thing -- that the arithmetic and the index math in the
// emitted CUDA C are the arithmetic and index math the Rust scalar twin
// (`frink_cuda::mul_mm_ref`) was tested against.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <memory>
#include <thread>
#include <vector>

struct Dim3 {
    unsigned int x, y, z;
};

// CUDA's four-float vector type, which the GEMM's inner loop reads its
// micro-tile operands through. Deliberately NOT `alignas(16)`: the
// kernel reinterpret-casts a `__shared__` row into one of these, and
// this shim maps `__shared__` onto a function-`static` array whose
// alignment nothing guarantees. Over-declaring the alignment would let
// the compiler assume something the host stand-in does not provide,
// which is a different bug from the one this tool is looking for.
//
// Its absence is why this tool checked NOTHING between the `float4`
// inner loop landing and 2026-09-09: every kind failed to COMPILE, the
// `set -e` at the top of run.sh aborted the script, and the run was
// simply never green rather than quietly wrong. A tool that cannot
// compile the thing it checks is worse than no tool.
struct float4 {
    float x, y, z, w;
};
thread_local Dim3 blockIdx;
thread_local Dim3 threadIdx;
Dim3 blockDim, gridDim;

struct Barrier {
    unsigned n, count = 0, gen = 0;
    std::mutex m;
    std::condition_variable cv;
    explicit Barrier(unsigned n) : n(n) {}
    // A lane that never arrives (a shuffle some lanes of its group do
    // not reach) would hang the check; it fails it instead.
    void wait() {
        std::unique_lock<std::mutex> lk(m);
        unsigned g = gen;
        if (++count == n) {
            count = 0;
            gen++;
            cv.notify_all();
        } else if (!cv.wait_for(lk, std::chrono::seconds(30), [&] { return gen != g; })) {
            fprintf(stderr, "barrier of %u: %u arrived and the rest never did\n", n, count);
            fflush(stderr);
            _Exit(3);
        }
    }
};
static Barrier* g_bar = nullptr;

static inline void __syncthreads(void) { g_bar->wait(); }
static inline float __int_as_float(int i) {
    float f;
    memcpy(&f, &i, 4);
    return f;
}

// A `__constant__` array is device-global read-only storage; on the
// host a plain namespace-scope array is the faithful stand-in. It is
// deliberately NOT `static const`: the codebook kinds are the only
// users, every one of them reads theirs, and `static const` would
// invite `-Wunused-const-variable` on any kind that stopped.
#define __constant__
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __restrict__

// ---- Warp-level pieces, used by the matvec host check only. ----
//
// CUDA's 128-bit unsigned vector, which the wide coalesced matvec reads
// a 16-byte run of quants through. Not `alignas(16)`, for the same
// reason `float4` above is not.
struct uint4 {
    unsigned int x, y, z, w;
};

// The warp shuffles, as CUDA defines them on a 32-lane warp and HIP on
// a wavefront of FRINK_SHIM_WAVE lanes (64 on CDNA; the matvec and
// decode_attn run.sh build their drivers at 32 and at 64; the NVIDIA-only
// tensor-core check runs at 32). A shuffle of `width` lanes works inside its
// own `width`-lane segment of the wavefront; `width` defaults to the
// wavefront, which is HIP's rule (and CUDA's, whose warp is 32), so a
// kernel that leaves it out reads across into the other logical warp
// at 64. The index rules are HIP's `__shfl`, `__shfl_down` and
// `__shfl_xor` (`amd_warp_functions.h`); at FRINK_SHIM_WAVE 32 they are
// CUDA's.
//
// Every lane publishes its value, the lanes the shuffle spans meet at
// their barrier, each reads its source, and they meet again before the
// slot can be reused. The barrier is per 32-lane segment for a shuffle
// of width 32 or less and per wavefront for a wider one, so a logical
// warp whose row is past the end may return before reducing without
// stalling the others; a wider shuffle some lanes of the wavefront do
// not reach fails the check (`Barrier::wait`). The drivers set the
// barriers up through `ShimWarps`.
#ifndef FRINK_SHIM_WAVE
#define FRINK_SHIM_WAVE 32
#endif
static Barrier** g_warp_bar = nullptr;  // per 32 lanes
static Barrier** g_wave_bar = nullptr;  // per FRINK_SHIM_WAVE lanes

template <typename T>
static T* shim_slots() {
    static T slots[1024];
    return slots;
}

static inline Barrier* shim_bar(unsigned t, int width) {
    return width <= 32 ? g_warp_bar[t / 32] : g_wave_bar[t / FRINK_SHIM_WAVE];
}

// `src` is the wavefront lane `lane` reads; the value comes back once
// every lane the shuffle spans has published.
template <typename T>
static inline T shim_shuffle(T v, unsigned src, int width) {
    const unsigned t = threadIdx.x;
    const unsigned lane = t % FRINK_SHIM_WAVE;
    T* slots = shim_slots<T>();
    slots[t] = v;
    shim_bar(t, width)->wait();
    const T r = slots[(t - lane) + src];
    shim_bar(t, width)->wait();
    return r;
}

static inline unsigned shim_lane() { return threadIdx.x % FRINK_SHIM_WAVE; }

template <typename T>
static inline T __shfl_down_sync(unsigned /*mask*/, T v, unsigned delta,
                                 int width = FRINK_SHIM_WAVE) {
    const unsigned lane = shim_lane();
    const unsigned w = (unsigned)width;
    // HIP: past the segment, a lane keeps its own value (CUDA's rule).
    const unsigned src = (lane % w) + delta < w ? lane + delta : lane;
    return shim_shuffle(v, src, width);
}

template <typename T>
static inline T __shfl_xor_sync(unsigned /*mask*/, T v, int lane_mask,
                                int width = FRINK_SHIM_WAVE) {
    const unsigned lane = shim_lane();
    const unsigned w = (unsigned)width;
    unsigned src = lane ^ (unsigned)lane_mask;
    // HIP: a partner past the lane's segment reads the lane itself.
    if (src >= ((lane + w) & ~(w - 1))) src = lane;
    return shim_shuffle(v, src, width);
}

template <typename T>
static inline T __shfl_sync(unsigned /*mask*/, T v, int src_lane, int width = FRINK_SHIM_WAVE) {
    const unsigned lane = shim_lane();
    const unsigned w = (unsigned)width;
    // HIP and CUDA: lane `src_lane` of the caller's own segment.
    const unsigned src = (lane & ~(w - 1)) + ((unsigned)src_lane & (w - 1));
    return shim_shuffle(v, src, width);
}

// The per-segment and per-wavefront barriers of a block of `threads`,
// installed while this lives. A last, partial group counts only the
// threads it has.
struct ShimWarps {
    std::vector<std::unique_ptr<Barrier>> own;
    std::vector<Barrier*> warp, wave;
    explicit ShimWarps(unsigned threads) {
        group(threads, 32, warp);
        group(threads, FRINK_SHIM_WAVE, wave);
        g_warp_bar = warp.data();
        g_wave_bar = wave.data();
    }
    void group(unsigned threads, unsigned n, std::vector<Barrier*>& out) {
        for (unsigned i = 0; i * n < threads; i++) {
            const unsigned in = (i + 1) * n <= threads ? n : threads - i * n;
            own.emplace_back(new Barrier(in));
            out.push_back(own.back().get());
        }
    }
};

// CUDA's integer `max`, which device code has without a header.
static inline int max(int a, int b) { return a > b ? a : b; }
