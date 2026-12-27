// Curve - AVX row kernels (compiled with -mavx -mssse3 or /arch:AVX)

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

#include "curve_simd.h"

#include <immintrin.h>

namespace {

// AVX lacks a hardware gather instruction (introduced in AVX2). Unroll 8-wide
// loads and lookups to reduce loop overhead while staying bit-exact.
inline int Lut16Row(const uint16_t *src, const uint16_t *lut, uint16_t *dst,
                    int width) {
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        const uint16_t s0 = src[x + 0];
        const uint16_t s1 = src[x + 1];
        const uint16_t s2 = src[x + 2];
        const uint16_t s3 = src[x + 3];
        const uint16_t s4 = src[x + 4];
        const uint16_t s5 = src[x + 5];
        const uint16_t s6 = src[x + 6];
        const uint16_t s7 = src[x + 7];

        const uint16_t d0 = lut[s0];
        const uint16_t d1 = lut[s1];
        const uint16_t d2 = lut[s2];
        const uint16_t d3 = lut[s3];
        const uint16_t d4 = lut[s4];
        const uint16_t d5 = lut[s5];
        const uint16_t d6 = lut[s6];
        const uint16_t d7 = lut[s7];

        const __m128i out = _mm_setr_epi16(
            static_cast<short>(d0), static_cast<short>(d1),
            static_cast<short>(d2), static_cast<short>(d3),
            static_cast<short>(d4), static_cast<short>(d5),
            static_cast<short>(d6), static_cast<short>(d7));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + x), out);
    }
    return x;
}

} // namespace

int CurveLut16RowAvx(const uint16_t *src, const uint16_t *lut, uint16_t *dst,
                     int width) {
    return Lut16Row(src, lut, dst, width);
}

#endif
