// Curve - AVX2 row kernels (compiled with -mavx2 or /arch:AVX2)

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

#include "curve_simd.h"

#include <immintrin.h>

namespace {

// 16-bit LUT: gather 4-byte words from the 16-bit table at byte offset
// 2*index (each word holds lut[index] and lut[index+1]; the low half is the
// wanted entry, so the table carries two spare entries at the end).
// Processes 16 samples per iteration to overlap independent gather latencies,
// then finishes any remaining 8-sample block.
inline int Lut16Row(const uint16_t *src, const uint16_t *lut, uint16_t *dst,
                    int width) {
    const __m128i lowMask = _mm_set1_epi32(0xFFFF);
    const int *lut32 = reinterpret_cast<const int *>(lut);
    int x = 0;

    for (; x + 16 <= width; x += 16) {
        const __m128i idx0 = _mm_cvtepu16_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + x + 0)));
        const __m128i idx1 = _mm_cvtepu16_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + x + 4)));
        const __m128i idx2 = _mm_cvtepu16_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + x + 8)));
        const __m128i idx3 = _mm_cvtepu16_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + x + 12)));

        const __m128i g0 = _mm_and_si128(_mm_i32gather_epi32(lut32, idx0, 2), lowMask);
        const __m128i g1 = _mm_and_si128(_mm_i32gather_epi32(lut32, idx1, 2), lowMask);
        const __m128i g2 = _mm_and_si128(_mm_i32gather_epi32(lut32, idx2, 2), lowMask);
        const __m128i g3 = _mm_and_si128(_mm_i32gather_epi32(lut32, idx3, 2), lowMask);

        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + x + 0),
                         _mm_packus_epi32(g0, g1));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + x + 8),
                         _mm_packus_epi32(g2, g3));
    }

    for (; x + 8 <= width; x += 8) {
        const __m128i idx0 = _mm_cvtepu16_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + x + 0)));
        const __m128i idx1 = _mm_cvtepu16_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + x + 4)));

        const __m128i g0 = _mm_and_si128(_mm_i32gather_epi32(lut32, idx0, 2), lowMask);
        const __m128i g1 = _mm_and_si128(_mm_i32gather_epi32(lut32, idx1, 2), lowMask);

        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + x),
                         _mm_packus_epi32(g0, g1));
    }

    return x;
}

} // namespace

int CurveLut16RowAvx2(const uint16_t *src, const uint16_t *lut, uint16_t *dst,
                      int width) {
    return Lut16Row(src, lut, dst, width);
}

#endif
