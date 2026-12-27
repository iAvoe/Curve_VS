// Curve - scalar reference kernels, CPU detection and kernel selection
// (see curve_simd.h).

#include "curve_simd.h"

void CurveLut8RowScalar(const uint8_t *src, const uint8_t *lut, uint8_t *dst,
                        int width) {
    int x = 0;
    for (; x + 4 <= width; x += 4) {
        const uint8_t s0 = src[x + 0];
        const uint8_t s1 = src[x + 1];
        const uint8_t s2 = src[x + 2];
        const uint8_t s3 = src[x + 3];
        dst[x + 0] = lut[s0];
        dst[x + 1] = lut[s1];
        dst[x + 2] = lut[s2];
        dst[x + 3] = lut[s3];
    }
    for (; x < width; ++x)
        dst[x] = lut[src[x]];
}

void CurveLut16RowScalar(const uint16_t *src, const uint16_t *lut,
                         uint16_t *dst, int width) {
    int x = 0;
    for (; x + 4 <= width; x += 4) {
        const uint16_t s0 = src[x + 0];
        const uint16_t s1 = src[x + 1];
        const uint16_t s2 = src[x + 2];
        const uint16_t s3 = src[x + 3];
        dst[x + 0] = lut[s0];
        dst[x + 1] = lut[s1];
        dst[x + 2] = lut[s2];
        dst[x + 3] = lut[s3];
    }
    for (; x < width; ++x)
        dst[x] = lut[src[x]];
}

// ---------------------------------------------------------------------------

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#include <immintrin.h>

// Level the CPU and the operating system support: 0 = none, 1 = AVX, 2 = AVX2.
static int DetectX86Level() {
    int info[4];
    __cpuid(info, 0);
    const int maxLeaf = info[0];
    if (maxLeaf < 1) return 0;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return 0;
    if ((_xgetbv(0) & 0x6) != 0x6) return 0; // XMM and YMM state enabled
    if (maxLeaf < 7) return 1;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) ? 2 : 1;
}
#else
static int DetectX86Level() {
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) return 2;
    if (__builtin_cpu_supports("avx")) return 1;
    return 0;
}
#endif

static const CurveKernels kScalar = {"C", nullptr};
static const CurveKernels kAvx = {"AVX", CurveLut16RowAvx};
static const CurveKernels kAvx2 = {"AVX2", CurveLut16RowAvx2};

const CurveKernels *CurveSelectKernels() {
    static const int level = DetectX86Level();
    return level == 2   ? &kAvx2
           : level == 1 ? &kAvx
                        : &kScalar;
}

#elif defined(__aarch64__) || defined(_M_ARM64)

static const CurveKernels kNeon = {"NEON", CurveLut16RowNeon};

const CurveKernels *CurveSelectKernels() { return &kNeon; }

#else

static const CurveKernels kScalar = {"C", nullptr};

const CurveKernels *CurveSelectKernels() { return &kScalar; }

#endif
