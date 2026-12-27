/*
 * Copyright (c) 2013 Clément Bœsch
 * VapourSynth port by HolyWu
 * VapourSynth API v4 port and SIMD optimization
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "curve_simd.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {

// ---------------------------------------------------------------------------
// RAII helper for VSNode
// ---------------------------------------------------------------------------

struct VSNodeDeleter {
    const VSAPI *vsapi;
    void operator()(VSNode *n) const noexcept {
        if (n && vsapi) vsapi->freeNode(n);
    }
};
using VSNodePtr = std::unique_ptr<VSNode, VSNodeDeleter>;

// ---------------------------------------------------------------------------
// Plane processing (SIMD kernels + scalar tail)
// ---------------------------------------------------------------------------

inline void applyLut8Plane(const uint8_t *srcBytes, ptrdiff_t srcStride,
                           uint8_t *dstBytes, ptrdiff_t dstStride, int width,
                           int height, const std::vector<uint8_t> &lut) noexcept {
    const uint8_t *table = lut.data();
    for (int y = 0; y < height; ++y) {
        CurveLut8RowScalar(srcBytes, table, dstBytes, width);
        srcBytes += srcStride;
        dstBytes += dstStride;
    }
}

inline void applyLut16Plane(const uint8_t *srcBytes, ptrdiff_t srcStride,
                            uint8_t *dstBytes, ptrdiff_t dstStride, int width,
                            int height, const std::vector<uint16_t> &lut,
                            const CurveKernels &k) noexcept {
    const uint16_t *table = lut.data();
    for (int y = 0; y < height; ++y) {
        const uint16_t *s = reinterpret_cast<const uint16_t *>(srcBytes);
        uint16_t *d = reinterpret_cast<uint16_t *>(dstBytes);
        int done = 0;
        if (k.lut16Row) done = k.lut16Row(s, table, d, width);
        CurveLut16RowScalar(s + done, table, d + done, width - done);
        srcBytes += srcStride;
        dstBytes += dstStride;
    }
}

// ---------------------------------------------------------------------------
// Spline interpolation
// ---------------------------------------------------------------------------

struct KeyPoint {
    double x;
    double y;
};

std::vector<KeyPoint> parsePoints(const std::vector<double> &p, int scale) {
    std::vector<KeyPoint> points;
    points.reserve(p.size() / 2);

    for (size_t i = 0; i < p.size(); i += 2) {
        const double x = p[i + 0];
        const double y = p[i + 1];

        if (x < 0.0 || x > 1.0 || y < 0.0 || y > 1.0)
            throw std::string{"invalid key point coordinates, x and y must be in the [0;1] range"};

        if (!points.empty()) {
            if (static_cast<int>(points.back().x * scale + 0.5) >= static_cast<int>(x * scale + 0.5))
                throw std::string{"key point coordinates are too close from each other or not strictly increasing on the x-axis"};
        }

        points.push_back({x, y});
    }

    if (points.size() == 1)
        throw std::string{"only one point is defined, this is unlikely to behave as you expect"};

    return points;
}

/**
 * Natural cubic spline interpolation
 * Finding curves using Cubic Splines notes by Steven Rauch and John Stockie
 */
void interpolate(const std::vector<KeyPoint> &points, uint16_t *y, int lutSize, int scale) {
    const int n = static_cast<int>(points.size());

    if (n == 0) {
        for (int i = 0; i < lutSize; ++i)
            y[i] = static_cast<uint16_t>(i);
        return;
    }

    std::vector<double> h(static_cast<size_t>(n - 1));
    for (int i = 0; i < n - 1; ++i)
        h[i] = points[i + 1].x - points[i].x;

    // Right-hand side of the polynomials, will be modified to contain the solution.
    std::vector<double> r(static_cast<size_t>(n), 0.0);
    for (int i = 1; i < n - 1; ++i) {
        const double yp = points[i - 1].y;
        const double yc = points[i].y;
        const double yn = points[i + 1].y;
        r[i] = 6.0 * ((yn - yc) / h[i] - (yc - yp) / h[i - 1]);
    }

    constexpr int BD = 0; // sub  diagonal (below main)
    constexpr int MD = 1; // main diagonal (center)
    constexpr int AD = 2; // sup  diagonal (above main)

    // Left-hand side of the polynomials into a tridiagonal matrix.
    std::vector<std::array<double, 3>> matrix(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        matrix[i][BD] = 0.0;
        matrix[i][MD] = 0.0;
        matrix[i][AD] = 0.0;
    }

    matrix[0][MD] = 1.0;
    matrix[n - 1][MD] = 1.0;
    for (int i = 1; i < n - 1; ++i) {
        matrix[i][BD] = h[i - 1];
        matrix[i][MD] = 2.0 * (h[i - 1] + h[i]);
        matrix[i][AD] = h[i];
    }

    // Tridiagonal solving of the linear system.
    for (int i = 1; i < n; ++i) {
        const double den = matrix[i][MD] - matrix[i][BD] * matrix[i - 1][AD];
        const double k = den != 0.0 ? 1.0 / den : 1.0;
        matrix[i][AD] *= k;
        r[i] = (r[i] - matrix[i][BD] * r[i - 1]) * k;
    }
    for (int i = n - 2; i >= 0; --i)
        r[i] = r[i] - matrix[i][AD] * r[i + 1];

    // Left padding.
    const int leftEnd = static_cast<int>(points.front().x * scale + 0.5);
    const uint16_t leftVal = static_cast<uint16_t>(
        std::min(std::max(static_cast<int>(points.front().y * scale + 0.5), 0), scale));
    for (int i = 0; i < leftEnd; ++i)
        y[i] = leftVal;

    // Compute the graph with x = [x0..xN].
    for (int i = 0; i < n - 1; ++i) {
        const double yc = points[i].y;
        const double yn = points[i + 1].y;

        const double a = yc;
        const double b = (yn - yc) / h[i] - h[i] * r[i] / 2.0 - h[i] * (r[i + 1] - r[i]) / 6.0;
        const double c = r[i] / 2.0;
        const double d = (r[i + 1] - r[i]) / (6.0 * h[i]);

        const int xStart = static_cast<int>(points[i].x * scale + 0.5);
        const int xEnd = static_cast<int>(points[i + 1].x * scale + 0.5);
        for (int x = xStart; x <= xEnd; ++x) {
            const double xx = static_cast<double>(x - xStart) / scale;
            const double yy = a + b * xx + c * xx * xx + d * xx * xx * xx;
            y[x] = static_cast<uint16_t>(
                std::min(std::max(static_cast<int>(yy * scale + 0.5), 0), scale));
        }
    }

    // Right padding.
    const int rightStart = static_cast<int>(points.back().x * scale + 0.5);
    const uint16_t rightVal = static_cast<uint16_t>(
        std::min(std::max(static_cast<int>(points.back().y * scale + 0.5), 0), scale));
    for (int i = rightStart; i < lutSize; ++i)
        y[i] = rightVal;
}

// ---------------------------------------------------------------------------
// Curve filter
// ---------------------------------------------------------------------------

struct CurveData {
    VSNode *node = nullptr;
    const VSVideoInfo *vi = nullptr; // borrowed; owned by node
    const VSAPI *vsapi = nullptr;
    const CurveKernels *k = nullptr;

    bool process[3] = {false, false, false};
    std::vector<uint8_t> lut8[3];
    std::vector<uint16_t> lut16[3];

    ~CurveData() {
        if (node && vsapi) vsapi->freeNode(node);
    }
};

const VSFrame *VS_CC curveGetFrame(int n, int activationReason,
                                   void *instanceData, void **,
                                   VSFrameContext *frameCtx, VSCore *core,
                                   const VSAPI *vsapi) {
    const auto *d = static_cast<const CurveData *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady) return nullptr;

    const VSFrame *src = vsapi->getFrameFilter(n, d->node, frameCtx);
    if (!src) return nullptr;

    const VSVideoFormat *fi = &d->vi->format;
    const VSFrame *fr[3] = {
        d->process[0] ? nullptr : src,
        d->process[1] ? nullptr : src,
        d->process[2] ? nullptr : src
    };
    const int pl[3] = {0, 1, 2};
    VSFrame *dst = vsapi->newVideoFrame2(fi, d->vi->width, d->vi->height, fr, pl, src, core);

    for (int plane = 0; plane < fi->numPlanes; ++plane) {
        if (!d->process[plane]) continue;

        const int w = vsapi->getFrameWidth(src, plane);
        const int h = vsapi->getFrameHeight(src, plane);
        const ptrdiff_t srcStride = vsapi->getStride(src, plane);
        const ptrdiff_t dstStride = vsapi->getStride(dst, plane);
        const uint8_t *sptr = vsapi->getReadPtr(src, plane);
        uint8_t *dptr = vsapi->getWritePtr(dst, plane);

        if (fi->bytesPerSample == 1)
            applyLut8Plane(sptr, srcStride, dptr, dstStride, w, h, d->lut8[plane]);
        else
            applyLut16Plane(sptr, srcStride, dptr, dstStride, w, h, d->lut16[plane], *d->k);
    }

    vsapi->freeFrame(src);
    return dst;
}

void VS_CC curveFree(void *instanceData, VSCore *, const VSAPI *) {
    delete static_cast<CurveData *>(instanceData);
}

void VS_CC curveCreate(const VSMap *in, VSMap *out, void *, VSCore *core,
                       const VSAPI *vsapi) {
    int err = 0;
    VSNodePtr node(vsapi->mapGetNode(in, "clip", 0, &err), {vsapi});
    if (err || !node) {
        vsapi->mapSetError(out, "Curve: clip is required");
        return;
    }

    auto d = std::make_unique<CurveData>();
    d->vi = vsapi->getVideoInfo(node.get());
    d->vsapi = vsapi;
    d->k = CurveSelectKernels();

    try {
        const VSVideoFormat *fi = &d->vi->format;
        if (!vsh::isConstantVideoFormat(d->vi) ||
            (fi->sampleType == stInteger && fi->bitsPerSample > 16) ||
            fi->sampleType == stFloat)
            throw std::string{"only constant format 8-16 bit integer input supported"};

        const int preset = vsapi->mapGetIntSaturated(in, "preset", 0, &err);
        const int presetVal = err ? 0 : preset;

        const double *r = vsapi->mapGetFloatArray(in, "r", &err);
        const int numR = vsapi->mapNumElements(in, "r");

        const double *g = vsapi->mapGetFloatArray(in, "g", &err);
        const int numG = vsapi->mapNumElements(in, "g");

        const double *b = vsapi->mapGetFloatArray(in, "b", &err);
        const int numB = vsapi->mapNumElements(in, "b");

        const double *y = vsapi->mapGetFloatArray(in, "y", &err);
        const int numY = vsapi->mapNumElements(in, "y");

        const double *u = vsapi->mapGetFloatArray(in, "u", &err);
        const int numU = vsapi->mapNumElements(in, "u");

        const double *v = vsapi->mapGetFloatArray(in, "v", &err);
        const int numV = vsapi->mapNumElements(in, "v");

        const double *master = vsapi->mapGetFloatArray(in, "master", &err);
        const int numMaster = vsapi->mapNumElements(in, "master");

        const char *acv = vsapi->mapGetData(in, "acv", 0, &err);
        if (err) acv = nullptr;

        const int numPlanes = vsapi->mapNumElements(in, "planes");

        for (int i = 0; i < 3; ++i)
            d->process[i] = (numPlanes <= 0 && i < fi->numPlanes);

        for (int i = 0; i < numPlanes; ++i) {
            const int plane = vsapi->mapGetIntSaturated(in, "planes", i, nullptr);

            if (plane < 0 || plane >= fi->numPlanes)
                throw std::string{"plane index out of range"};

            if (d->process[plane])
                throw std::string{"plane specified twice"};

            d->process[plane] = true;
        }

        if (presetVal < 0 || presetVal > 10)
            throw std::string{"preset must be 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, or 10"};

        if (r && (numR & 1))
            throw std::string{"the number of elements in r must be a multiple of 2"};

        if (g && (numG & 1))
            throw std::string{"the number of elements in g must be a multiple of 2"};

        if (b && (numB & 1))
            throw std::string{"the number of elements in b must be a multiple of 2"};

        if (y && (numY & 1))
            throw std::string{"the number of elements in y must be a multiple of 2"};

        if (u && (numU & 1))
            throw std::string{"the number of elements in u must be a multiple of 2"};

        if (v && (numV & 1))
            throw std::string{"the number of elements in v must be a multiple of 2"};

        if (master && (numMaster & 1))
            throw std::string{"the number of elements in master must be a multiple of 2"};

        std::vector<double> curve[4];

        if (r && numR > 0)
            curve[0].assign(r, r + numR);

        if (g && numG > 0)
            curve[1].assign(g, g + numG);

        if (b && numB > 0)
            curve[2].assign(b, b + numB);

        // y/u/v target planes 0/1/2 directly (the Y, U, V planes of a YUV
        // clip); they take priority over r/g/b when both are given.
        if (y && numY > 0)
            curve[0].assign(y, y + numY);

        if (u && numU > 0)
            curve[1].assign(u, u + numU);

        if (v && numV > 0)
            curve[2].assign(v, v + numV);

        if (master && numMaster > 0)
            curve[3].assign(master, master + numMaster);

        if (acv) {
            FILE *acvFile = nullptr;

#ifdef _WIN32
            const int requiredSize = MultiByteToWideChar(CP_UTF8, 0, acv, -1, nullptr, 0);
            std::unique_ptr<wchar_t[]> wbuffer = std::make_unique<wchar_t[]>(requiredSize);
            MultiByteToWideChar(CP_UTF8, 0, acv, -1, wbuffer.get(), requiredSize);
            acvFile = _wfopen(wbuffer.get(), L"rb");
#else
            acvFile = std::fopen(acv, "rb");
#endif
            if (!acvFile)
                throw std::string{"error opening file "} + acv + " (" + std::strerror(errno) + ")";

            if (std::fseek(acvFile, 0, SEEK_END)) {
                std::fclose(acvFile);
                throw std::string{"error seeking to the end of file "} + acv + " (" + std::strerror(errno) + ")";
            }

            long size = std::ftell(acvFile);
            if (size < 0) {
                std::fclose(acvFile);
                throw std::string{"error determining the size of file "} + acv + " (" + std::strerror(errno) + ")";
            }

            std::rewind(acvFile);

            std::vector<uint8_t> buffer(static_cast<size_t>(size));
            if (size > 0 && std::fread(buffer.data(), 1, static_cast<size_t>(size), acvFile) != static_cast<size_t>(size)) {
                std::fclose(acvFile);
                throw std::string{"error reading file "} + acv + " (" + std::strerror(errno) + ")";
            }

            std::fclose(acvFile);

            const uint8_t *buf = buffer.data();

#define READ16(dst) do {                         \
    if (size < 2)                                \
        throw std::string{"invalid acv file"};   \
    dst = (buf[0] << 8) | buf[1];                \
    buf += 2;                                    \
    size -= 2;                                   \
} while (0)

            int version = 0;
            int numCurves = 0;
            constexpr int curveIndex[] = {3, 0, 1, 2};
            READ16(version);
            (void)version;
            READ16(numCurves);

            for (int i = 0; i < std::min(numCurves, 4); ++i) {
                int numPoints = 0;
                READ16(numPoints);
                std::vector<double> acvCurve;
                acvCurve.reserve(static_cast<size_t>(numPoints) * 2);
                const int j = curveIndex[i];

                for (int n = 0; n < numPoints; ++n) {
                    int y = 0, x = 0;
                    READ16(y);
                    READ16(x);
                    acvCurve.push_back(x / 255.0);
                    acvCurve.push_back(y / 255.0);
                }

                if (curve[j].empty() && !acvCurve.empty())
                    curve[j] = std::move(acvCurve);
            }

#undef READ16
        }

        if (presetVal == 1) {
            if (curve[0].empty())
                curve[0] = {0.129, 1, 0.466, 0.498, 0.725, 0};
            if (curve[1].empty())
                curve[1] = {0.109, 1, 0.301, 0.498, 0.517, 0};
            if (curve[2].empty())
                curve[2] = {0.098, 1, 0.235, 0.498, 0.423, 0};
        } else if (presetVal == 2) {
            if (curve[0].empty())
                curve[0] = {0, 0, 0.25, 0.156, 0.501, 0.501, 0.686, 0.745, 1, 1};
            if (curve[1].empty())
                curve[1] = {0, 0, 0.25, 0.188, 0.38, 0.501, 0.745, 0.815, 1, 0.815};
            if (curve[2].empty())
                curve[2] = {0, 0, 0.231, 0.094, 0.709, 0.874, 1, 1};
        } else if (presetVal == 3) {
            if (curve[3].empty())
                curve[3] = {0, 0, 0.5, 0.4, 1, 1};
        } else if (presetVal == 4) {
            if (curve[3].empty())
                curve[3] = {0, 0, 0.149, 0.066, 0.831, 0.905, 0.905, 0.98, 1, 1};
        } else if (presetVal == 5) {
            if (curve[3].empty())
                curve[3] = {0, 0, 0.4, 0.5, 1, 1};
        } else if (presetVal == 6) {
            if (curve[3].empty())
                curve[3] = {0, 0, 0.305, 0.286, 0.694, 0.713, 1, 1};
        } else if (presetVal == 7) {
            if (curve[3].empty())
                curve[3] = {0, 0, 0.286, 0.219, 0.639, 0.643, 1, 1};
        } else if (presetVal == 8) {
            if (curve[3].empty())
                curve[3] = {0, 1, 1, 0};
        } else if (presetVal == 9) {
            if (curve[3].empty())
                curve[3] = {0, 0, 0.301, 0.196, 0.592, 0.6, 0.686, 0.737, 1, 1};
        } else if (presetVal == 10) {
            if (curve[0].empty())
                curve[0] = {0, 0.11, 0.42, 0.51, 1, 0.95};
            if (curve[1].empty())
                curve[1] = {0, 0, 0.5, 0.48, 1, 1};
            if (curve[2].empty())
                curve[2] = {0, 0.22, 0.49, 0.44, 1, 0.8};
        }

        const int lutSize = 1 << fi->bitsPerSample;
        const int scale = lutSize - 1;
        std::vector<uint16_t> graph[4];

        for (int i = 0; i < 4; ++i) {
            graph[i].resize(static_cast<size_t>(lutSize));
            const std::vector<KeyPoint> points = parsePoints(curve[i], scale);
            interpolate(points, graph[i].data(), lutSize, scale);
        }

        if (!curve[3].empty()) {
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < lutSize; ++j)
                    graph[i][j] = graph[3][graph[i][j]];
            }
        }

        // Skip processing entirely (zero-copy passthrough in newVideoFrame2)
        // for planes whose combined curve is the identity.
        for (int i = 0; i < fi->numPlanes; ++i) {
            if (!d->process[i]) continue;
            if (curve[i].empty() && curve[3].empty()) {
                d->process[i] = false;
                continue;
            }
            if (fi->bytesPerSample == 1) {
                d->lut8[i].resize(static_cast<size_t>(lutSize));
                for (int j = 0; j < lutSize; ++j)
                    d->lut8[i][j] = static_cast<uint8_t>(graph[i][j]);
            } else {
                // Two spare entries: the AVX2 gather reads the 4-byte word
                // holding entries [j, j+1] of this 16-bit table.
                d->lut16[i].resize(static_cast<size_t>(lutSize) + 2, 0);
                for (int j = 0; j < lutSize; ++j)
                    d->lut16[i][j] = graph[i][j];
            }
        }
    } catch (const std::string &error) {
        vsapi->mapSetError(out, ("Curve: " + error).c_str());
        return;
    }

    d->node = node.release();
    CurveData *raw = d.release();
    VSFilterDependency deps[] = {{raw->node, rpStrictSpatial}};
    vsapi->createVideoFilter(out, "Curve", raw->vi, curveGetFrame, curveFree,
                             fmParallel, deps, 1, raw, core);
}

} // namespace

// ---------------------------------------------------------------------------
// Plugin entry point (API 4)
// ---------------------------------------------------------------------------

VS_EXTERNAL_API(void)
VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *vspapi) {
    vspapi->configPlugin("com.holywu.curve", "curve",
                         "Apply color adjustments using curves",
                         VS_MAKE_VERSION(4, 0), VAPOURSYNTH_API_VERSION, 0, plugin);
    vspapi->registerFunction(
        "Curve",
        "clip:vnode;"
        "preset:int:opt;"
        "r:float[]:opt;"
        "g:float[]:opt;"
        "b:float[]:opt;"
        "y:float[]:opt;"
        "u:float[]:opt;"
        "v:float[]:opt;"
        "master:float[]:opt;"
        "acv:data:opt;"
        "planes:int[]:opt;",
        "clip:vnode;",
        curveCreate, nullptr, plugin);
}
