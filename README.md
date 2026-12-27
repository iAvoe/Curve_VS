Description
===========

Apply color adjustments using curves (VapourSynth API v4).

This filter is similar to Adobe Photoshop and GIMP curves tools. Each plane has its values defined by *N* key points tied from each other using a smooth curve. The x-axis represents the pixel values from the input frame, and the y-axis the new pixel values to be set for the output frame.

By default, a curve is defined by the two points *(0;0)* and *(1;1)*. This creates a straight line where each original pixel value is "adjusted" to its own value, which means no change to the image.

The filter allows you to redefine these two points and add some more. A new curve (using a natural cubic spline interpolation) will be defined to pass smoothly through all these new coordinates. The new defined points need to be strictly increasing over the x-axis, and their x and y values must be in the *[0;1]* interval. If the computed curves happened to go outside the vector spaces, the values will be clipped accordingly.

Features
========

* **VapourSynth API v4** (`VapourSynthPluginInit2`) with bundled `VapourSynth4.h` / `VSHelper4.h` headers (no link dependency on `libvapoursynth`).
* **Multi-platform SIMD dispatch**: runtime CPU detection with separate per-ISA static libraries:
  * **x86 / x86_64**: dual-pipelined **AVX2** gather (`_mm_i32gather_epi32`) for 9–16 bit LUT lookups (16 samples/iter), **AVX** 8-wide unrolled fallback, and 4x-unrolled scalar fallback.
  * **AArch64**: **NEON** 8-wide vector load/store kernel.
  * **Other architectures**: portable 4x-unrolled scalar fallback.
* **Identity plane passthrough**: planes whose effective curve is identity are passed through zero-copy via `newVideoFrame2`.
* **RAII safety**: all VapourSynth node handles and spline solver buffers are managed with RAII.

Usage
=====

    curve.Curve(clip clip[, int preset=0, float[] r=None, float[] g=None, float[] b=None, float[] y=None, float[] u=None, float[] v=None, float[] master=None, string acv=None, int[] planes=[0, 1, 2]])

* `clip`: Clip to process. Any planar format with integer sample type of 8–16 bit depth is supported.
* `preset`: Selects one of the available color presets. Can be combined with `r`, `g`, `b` (explicit parameters take priority). Presets 1, 2, 10 are defined in RGB and should not be applied to YUV clips. Other presets can be used on YUV clips, applying only the first plane except preset 8.
  * 0 = none
  * 1 = color negative
  * 2 = cross process
  * 3 = darker
  * 4 = increase contrast
  * 5 = lighter
  * 6 = linear contrast
  * 7 = medium contrast
  * 8 = negative
  * 9 = strong contrast
  * 10 = vintage
* `r`: Key points for the red / Y plane.
* `g`: Key points for the green / U plane.
* `b`: Key points for the blue / V plane.
* `y`, `u`, `v`: Key points for the Y, U, V planes, applied directly to planes 0, 1, 2 (the YUV-oriented aliases of `r`, `g`, `b`). They take priority over `r`, `g`, `b` when both are given for the same plane.
* `master`: Master key points (second-pass LUT applied after `r`/`g`/`b`).
* `acv`: Path to a Photoshop curves file (`.acv`).
* `planes`: Planes to process. Unprocessed planes are passed through untouched.

Compilation
===========

```bash
meson setup build
meson compile -C build
meson test -C build --print-errorlogs
meson install -C build
```

Project Structure
=================

```
src/
  curve_simd.h        SIMD kernel interface (no inline/STL headers)
  curve_simd.cpp      Scalar fallback kernels & runtime CPU dispatch
  curve_x86_avx.cpp   x86 AVX kernel
  curve_x86_avx2.cpp  x86 AVX2 dual-gather 16-bit LUT kernel
  curve_neon.cpp      AArch64 NEON kernel
  curve_vs.cpp        VapourSynth API v4 plugin frontend
test/
  test_kernels.cpp    Host-independent SIMD vs scalar bit-exactness test
  test_curve.py       End-to-end VapourSynth functional test
vapoursynth/
  VapourSynth4.h      Bundled API v4 header
  VSHelper4.h         Bundled API v4 helper header
```

License
=======

LGPL-3.0-or-later (see `LICENSE`).
