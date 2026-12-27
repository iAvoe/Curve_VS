// Curve - SIMD row kernels (x86-64/x86: AVX2, AVX; AArch64: NEON)
//
// Each kernel reproduces the scalar reference loops bit for bit, so the scalar
// fallback and every SIMD level produce identical output. A kernel processes
// whole vectors and returns the number of samples it produced; the caller
// finishes the tail with the scalar reference (a null pointer means
// "scalar only").
//
// Table lookups for 8-bit data stay scalar (4x unrolled) on every level
// because a general 256-entry byte LUT has no cheap vector primitive.
// 16-bit LUT lookups (9-16 bit integer) use AVX2 gather on x86/x86_64; the
// table carries two spare entries at the end so every 4-byte gather word
// remains in bounds even at index (lutSize - 1).
//
// This header is included by translation units compiled with a fixed ISA
// (-mavx2, /arch:AVX2, ...). It must stay free of inline functions and C++
// library headers: the linker would otherwise be free to keep the wide-encoded
// copy of such a function for the whole binary.

#ifndef CURVE_SIMD_H
#define CURVE_SIMD_H

#include <stdint.h>
#include <stddef.h>

// Row kernels: process as many whole blocks as fit into one plane row and
// return how many samples they produced; the caller finishes the row with the
// scalar reference.
typedef int (*CurveLut16RowFn)(const uint16_t *src, const uint16_t *lut,
                               uint16_t *dst, int width);

// The scalar reference implementations, used directly on CPUs without SIMD
// and for the tail of every SIMD row.
void CurveLut8RowScalar(const uint8_t *src, const uint8_t *lut, uint8_t *dst,
                        int width);
void CurveLut16RowScalar(const uint16_t *src, const uint16_t *lut,
                         uint16_t *dst, int width);

struct CurveKernels {
    const char *name;
    CurveLut16RowFn lut16Row; // may be null: scalar only
};

// Kernels for the best level the CPU supports.
const CurveKernels *CurveSelectKernels();

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
int CurveLut16RowAvx2(const uint16_t *src, const uint16_t *lut, uint16_t *dst,
                      int width);
int CurveLut16RowAvx(const uint16_t *src, const uint16_t *lut, uint16_t *dst,
                     int width);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
int CurveLut16RowNeon(const uint16_t *src, const uint16_t *lut, uint16_t *dst,
                      int width);
#endif

#endif // CURVE_SIMD_H
