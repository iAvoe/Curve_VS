"""End-to-end test for the curve plugin against the installed VapourSynth.

Usage: python test/test_curve.py [path/to/curve.so]
"""

import ctypes
import os
import sys

import numpy as np
import vapoursynth as vs

core = vs.core

PLUGIN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "curve.dll")

failures = 0


def check(name, ok, detail=""):
    global failures
    status = "PASS" if ok else "FAIL"
    print(f"{status}: {name} {detail}")
    if not ok:
        failures += 1


def read_plane(frame, plane, dtype, w, h):
    stride = frame.get_stride(plane)
    ptr = frame.get_read_ptr(plane)
    addr = ptr.value if hasattr(ptr, "value") else int(ptr)
    buf = np.ctypeslib.as_array((ctypes.c_uint8 * (stride * h)).from_address(addr))
    rows = buf.reshape(h, stride)[:, : w * dtype().itemsize]
    return np.array(rows).view(dtype)


def get_plane(clip, plane, dtype, w, h):
    return read_plane(clip.get_frame(0), plane, dtype, w, h)


def write_plane(frame, plane, rows, stride, dtype=np.uint8):
    ptr = frame.get_write_ptr(plane)
    addr = ptr.value if hasattr(ptr, "value") else int(ptr)
    itemsize = dtype().itemsize
    buf = (ctypes.c_uint8 * (stride * len(rows))).from_address(addr)
    for y, row in enumerate(rows):
        arr = np.asarray(row, dtype=dtype).tobytes()
        base = y * stride
        buf[base : base + len(arr)] = arr


def make_ramp_clip(w=64, h=64, fmt=vs.YUV420P8, dtype=np.uint8):
    max_val = 255 if dtype == np.uint8 else 65535
    clip = core.std.BlankClip(width=w, height=h, format=fmt, length=1)
    y = [[(x + row * w) % (max_val + 1) for x in range(w)] for row in range(h)]
    u = [[(x * 7 + 3) % (max_val + 1) for x in range(w // 2)] for _ in range(h // 2)]
    v = [[(x * 3 + 11) % (max_val + 1) for x in range(w // 2)] for _ in range(h // 2)]

    def fill(n, f):
        out = f.copy()
        for plane, rows in enumerate((y, u, v)):
            write_plane(out, plane, rows, out.get_stride(plane), dtype=dtype)
        return out

    return core.std.ModifyFrame(clip, clip, fill)


def main():
    if not hasattr(core, "curve"):
        core.std.LoadPlugin(PLUGIN)
    plugin = core.curve
    check("plugin loads", hasattr(plugin, "Curve"))

    # --- 8-bit YUV420P8 ---
    clip8 = make_ramp_clip(64, 64, vs.YUV420P8, np.uint8)
    w, h = clip8.width, clip8.height
    y8 = get_plane(clip8, 0, np.uint8, w, h)
    u8 = get_plane(clip8, 1, np.uint8, w // 2, h // 2)
    v8 = get_plane(clip8, 2, np.uint8, w // 2, h // 2)

    ident = plugin.Curve(clip8)
    check("identity (8-bit Y)", np.array_equal(get_plane(ident, 0, np.uint8, w, h), y8))
    check("identity (8-bit U)", np.array_equal(get_plane(ident, 1, np.uint8, w // 2, h // 2), u8))
    check("identity (8-bit V)", np.array_equal(get_plane(ident, 2, np.uint8, w // 2, h // 2), v8))

    # preset 8 = negative (0,1 -> 1,0)
    neg8 = plugin.Curve(clip8, preset=8)
    check("preset=8 negative (8-bit Y)", np.array_equal(get_plane(neg8, 0, np.uint8, w, h), 255 - y8))
    check("preset=8 negative (8-bit U)", np.array_equal(get_plane(neg8, 1, np.uint8, w // 2, h // 2), 255 - u8))
    check("preset=8 negative (8-bit V)", np.array_equal(get_plane(neg8, 2, np.uint8, w // 2, h // 2), 255 - v8))

    # planes=[0] leaves U/V untouched
    neg_y = plugin.Curve(clip8, preset=8, planes=[0])
    check("planes=[0] Y modified", np.array_equal(get_plane(neg_y, 0, np.uint8, w, h), 255 - y8))
    check("planes=[0] U untouched", np.array_equal(get_plane(neg_y, 1, np.uint8, w // 2, h // 2), u8))
    check("planes=[0] V untouched", np.array_equal(get_plane(neg_y, 2, np.uint8, w // 2, h // 2), v8))

    # --- y/u/v target planes 0/1/2 (Y/U/V) directly ---
    y_only = plugin.Curve(clip8, y=[0, 1, 1, 0])
    check("y=[0,1,1,0] inverts Y only",
          np.array_equal(get_plane(y_only, 0, np.uint8, w, h), 255 - y8)
          and np.array_equal(get_plane(y_only, 1, np.uint8, w // 2, h // 2), u8)
          and np.array_equal(get_plane(y_only, 2, np.uint8, w // 2, h // 2), v8))

    uv_only = plugin.Curve(clip8, u=[0, 1, 1, 0], v=[0, 1, 1, 0])
    check("u/v=[0,1,1,0] invert U and V only",
          np.array_equal(get_plane(uv_only, 0, np.uint8, w, h), y8)
          and np.array_equal(get_plane(uv_only, 1, np.uint8, w // 2, h // 2), 255 - u8)
          and np.array_equal(get_plane(uv_only, 2, np.uint8, w // 2, h // 2), 255 - v8))

    # y takes priority over r for plane 0
    prio = plugin.Curve(clip8, r=[0, 1, 1, 0], y=[0, 0, 1, 1])
    check("y overrides r (identity Y)", np.array_equal(get_plane(prio, 0, np.uint8, w, h), y8))

    # --- 16-bit RGB48 (exercises AVX2 gather + spare entries at 65535) ---
    rgb16 = core.std.BlankClip(width=67, height=17, format=vs.RGB48, color=(0, 32768, 65535))
    neg16 = plugin.Curve(rgb16, preset=8)
    check("preset=8 RGB48 plane 0", np.all(get_plane(neg16, 0, np.uint16, 67, 17) == 65535))
    check("preset=8 RGB48 plane 1", np.all(get_plane(neg16, 1, np.uint16, 67, 17) == 32767))
    check("preset=8 RGB48 plane 2", np.all(get_plane(neg16, 2, np.uint16, 67, 17) == 0))

    # --- 10-bit YUV420P10 ---
    clip10 = core.std.BlankClip(width=64, height=16, format=vs.YUV420P10, color=(100, 512, 900))
    neg10 = plugin.Curve(clip10, preset=8)
    check("preset=8 10-bit Y", np.all(get_plane(neg10, 0, np.uint16, 64, 16) == 923))
    check("preset=8 10-bit U", np.all(get_plane(neg10, 1, np.uint16, 32, 8) == 511))
    check("preset=8 10-bit V", np.all(get_plane(neg10, 2, np.uint16, 32, 8) == 123))

    # --- master composition ---
    comp = plugin.Curve(clip8, r=[0, 1, 1, 0], master=[0, 1, 1, 0], planes=[0])
    check("double negative master+r identity", np.array_equal(get_plane(comp, 0, np.uint8, w, h), y8))

    print("FAILURES:", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
