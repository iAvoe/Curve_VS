// Curve - NEON row kernels (AArch64; NEON is baseline, no extra flags needed)

#if defined(__aarch64__) || defined(_M_ARM64)

#include "curve_simd.h"

#include <arm_neon.h>

namespace {

// AArch64 NEON lacks a hardware 16-bit gather instruction. Batch 8-wide
// vector loads/stores around scalar table lookups to minimize loop overhead
// and keep results bit-exact.
inline int Lut16Row(const uint16_t *src, const uint16_t *lut, uint16_t *dst,
                    int width) {
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        const uint16x8_t v = vld1q_u16(src + x);
        uint16x8_t out = vdupq_n_u16(0);
        out = vsetq_lane_u16(lut[vgetq_lane_u16(v, 0)], out, 0);
        out = vsetq_lane_u16(lut[vgetq_lane_u16(v, 1)], out, 1);
        out = vsetq_lane_u16(lut[vgetq_lane_u16(v, 2)], out, 2);
        out = vsetq_lane_u16(lut[vgetq_lane_u16(v, 3)], out, 3);
        out = vsetq_lane_u16(lut[vgetq_lane_u16(v, 4)], out, 4);
        out = vsetq_lane_u16(lut[vgetq_lane_u16(v, 5)], out, 5);
        out = vsetq_lane_u16(lut[vgetq_lane_u16(v, 6)], out, 6);
        out = vsetq_lane_u16(lut[vgetq_lane_u16(v, 7)], out, 7);
        vst1q_u16(dst + x, out);
    }
    return x;
}

} // namespace

int CurveLut16RowNeon(const uint16_t *src, const uint16_t *lut, uint16_t *dst,
                      int width) {
    return Lut16Row(src, lut, dst, width);
}

#endif
