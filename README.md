## Description

Apply color adjustments using curves (VapourSynth API v4).

This filter is similar to Adobe Photoshop and GIMP curves tools. Each plane has its values defined by *N* key points tied from each other using a smooth curve. The x-axis represents the pixel values from the input frame, and the y-axis the new pixel values to be set for the output frame.

By default, a curve is defined by the two points *(0,0)* and *(1,1)*. This creates a straight line where each original pixel value is "adjusted" to its own value, which means no change to the image.

The filter allows you to redefine these two points and add some more. A new curve (using a natural cubic spline interpolation) will be defined to pass smoothly through all these new coordinates. The new defined points need to be strictly increasing over the x-axis, and their x and y values must be in the *[0;1]* interval. If the computed curves happened to go outside the vector spaces, the values will be clipped accordingly.

## Features

* **VapourSynth API v4** (`VapourSynthPluginInit2`) with bundled `VapourSynth4.h` / `VSHelper4.h` headers (no link dependency on `libvapoursynth`).
* **Multi-platform SIMD dispatch**: runtime CPU detection with separate per-ISA static libraries:
  * **x86 / x86_64**: dual-pipelined **AVX2** gather (`_mm_i32gather_epi32`) for 9–16 bit LUT lookups (16 samples/iter), **AVX** 8-wide unrolled fallback, and 4x-unrolled scalar fallback.
  * **AArch64**: **NEON** 8-wide vector load/store kernel.
  * **Other architectures**: portable 4x-unrolled scalar fallback.
* **Identity plane passthrough**: planes whose effective curve is identity are passed through zero-copy via `newVideoFrame2`.
* **RAII safety**: all VapourSynth node handles and spline solver buffers are managed with RAII.

## Usage

```python
curve.Curve(clip clip[,
    int preset=0,
    float[] r=None, float[] g=None, float[] b=None,
    float[] y=None, float[] u=None, float[] v=None,
    float[] master=None,
    string acv=None,
    int[] planes=[0, 1, 2]])
```

* `clip`: Clip to process. Any planar format with integer sample type of 8–16 bit depth is supported.
* `preset`: Selects one of the available color presets.
  * Can be combined with `r`, `g`, `b` (explicit parameters take priority).
* `r`, `g`, `b`: Key points for plane 0/red/Y, 1/green/U, 2/blue/V.
* `y`, `u`, `v`: Aliases of `r`, `g`, `b`. They also override `r`, `g`, `b` when both are given
* `master`: Master key points (second-pass LUT applied after `r`/`g`/`b`).
* `acv`: Path to a Photoshop curves file (`.acv`).
* `planes`: Planes to process (in list) or bypass (not in list)

### Value Ranges and Examples

| `preset` | Description | YUV clips |
|:---:|---|---|
| 0 | None | — |
| 1 | Color negative | Not applicable |
| 2 | Cross process | Not applicable |
| 3 | Darker | Luma plane only |
| 4 | Increase contrast | Luma plane only |
| 5 | Lighter | Luma plane only |
| 6 | Linear contrast | Luma plane only |
| 7 | Medium contrast | Luma plane only |
| 8 | Negative | — |
| 9 | Strong contrast | Luma plane only |
| 10 | Vintage | Not applicable |

`r`/`y`/, `g`/`u`/, `b`/`v`:
* All values are ranged inbetween 0–1
* Expressing paired, comma separated coordinates
* Defined within an array

Create 3 key points, but since they align straight, a 45° line will be created, resulting to no changes

```python
clip = core.curve.Curve(clip, y=[0,0, 0.5,0.5 1,1])
```

Create a downward curve, compressing the luma plane:

```python
clip = core.curve.Curve(clip, y=[0,0, 0.419608,0.49804, 1,1])
```

## Build

```bash
meson setup build
meson compile -C build
meson test -C build --print-errorlogs
meson install -C build
```

## Project Structure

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

## License

LGPL-3.0-or-later (see `LICENSE`).