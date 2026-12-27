// Curve - host-independent check: every SIMD kernel against the scalar
// reference loops, bit for bit (including tail widths and max LUT index).

#include "curve_simd.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int gFailures = 0;

void fail(const char *what, int width, int variant) {
    std::printf("FAIL: %s (width=%d, variant=%d)\n", what, width, variant);
    ++gFailures;
}

void runLut8(int width, int variant) {
    std::mt19937 rng(1234u + width * 11 + variant);
    std::vector<uint8_t> src(width), ref(width), got(width);
    std::vector<uint8_t> lut(256, 0);
    for (auto &v : src) v = static_cast<uint8_t>(rng());
    for (auto &v : lut) v = static_cast<uint8_t>(rng());

    for (int x = 0; x < width; ++x) ref[x] = lut[src[x]];
    CurveLut8RowScalar(src.data(), lut.data(), got.data(), width);
    if (width > 0 && std::memcmp(ref.data(), got.data(), got.size()) != 0)
        fail("lut8", width, variant);
}

void runLut16Kernel(const char *name, CurveLut16RowFn fn, int width, int variant, bool boundary) {
    std::mt19937 rng(5678u + width * 13 + variant);
    std::vector<uint16_t> src(width), ref(width), got(width);
    std::vector<uint16_t> lut(65538, 0); // two spare entries for the AVX2 gather
    for (auto &v : lut) v = static_cast<uint16_t>(rng());
    for (int x = 0; x < width; ++x) {
        if (boundary && (x % 3 == 0))
            src[x] = 65535;
        else if (boundary && (x % 3 == 1))
            src[x] = 0;
        else
            src[x] = static_cast<uint16_t>(rng());
    }

    CurveLut16RowScalar(src.data(), lut.data(), ref.data(), width);
    int done = 0;
    if (fn) done = fn(src.data(), lut.data(), got.data(), width);
    CurveLut16RowScalar(src.data() + done, lut.data(), got.data() + done, width - done);

    if (done < 0 || done > width)
        fail(name, width, variant);
    if (width > 0 && std::memcmp(ref.data(), got.data(), ref.size() * sizeof(uint16_t)) != 0)
        fail(name, width, variant);
}

} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const CurveKernels *k = CurveSelectKernels();
    std::printf("selected kernels: %s\n", k->name);

    for (int width = 0; width <= 200; ++width) {
        runLut8(width, 0);
        runLut16Kernel(k->name, k->lut16Row, width, 0, false);
        runLut16Kernel(k->name, k->lut16Row, width, 1, true);
    }
    for (int width : {255, 256, 4095, 4096, 8192}) {
        runLut8(width, 2);
        runLut16Kernel(k->name, k->lut16Row, width, 2, false);
        runLut16Kernel(k->name, k->lut16Row, width, 3, true);
    }

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    // Also verify AVX kernel directly if compiled on x86.
    for (int width : {0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 255}) {
        runLut16Kernel("AVX", CurveLut16RowAvx, width, 4, true);
    }
#endif

    if (gFailures == 0) std::printf("All kernel checks passed.\n");
    return gFailures == 0 ? 0 : 1;
}
