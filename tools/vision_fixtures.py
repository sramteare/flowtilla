"""Golden files for the normalize port (`crates/flowtilla-models/src/vision/`).

Run from the repository root with the reference venv's Python (generated with
Pillow 12.3.0):

    BASALT_REF=<checkout> $BASALT_REF/.venv/bin/python -I tools/vision_fixtures.py

(or via `tools/goldens/run.py`).

The goldens are `crates/flowtilla-models/tests/data/vision/goldens.json`.
What they pin:

* the EXIF Orientation mapping of `serve/engine/vision.py::Vision._converted`
  (`ImageOps.exif_transpose`), verified here losslessly with PNG files carrying an
  eXIf chunk (JPEG is lossy, so the JPEG cases below check structure, not
  exact pixels);
* the pixels of `Vision.normalize`'s conversion path
  (`serve/engine/vision.py::Vision._converted`) for the lossless formats this
  port decodes (TIFF, PPM): the expected pixels are what the reference's own
  code produces, so the Rust port proves pixel equality against them;
* passthrough magics (`serve/engine/vision.py::Vision.normalize`): the bytes
  a passthrough returns unchanged.

The pixel-budget TIFFs are built by the Rust tests themselves (the port of
`serve/tests/test_vision_pixel_budget.py`'s `tiff()`), so they need no
goldens.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

from PIL import Image, ImageOps
import importlib.util as _pin_importlib
sys.dont_write_bytecode = True
_pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
_pin_mod = _pin_importlib.module_from_spec(_pin_spec)
_pin_spec.loader.exec_module(_pin_mod)
_pin_mod.require_pin(__file__)

OUT = Path(__file__).resolve().parents[1] / "crates/flowtilla-models/tests/data/vision/goldens.json"

# `serve/engine/vision.py::PILLOW_FORMATS`: what Pillow decodes for a client, minus the formats this port
# does not carry (AVIF/HEIF need the heavier codec deps; see the module docs).
# The generator only writes cases for the formats the port decodes.


def converted_pixels(data: bytes) -> tuple[int, int, list]:
    """The pixels `serve/engine/vision.py::Vision._converted` produces, decoded:
    the reference's own conversion path, replicated here so the goldens are the
    reference's pixels and not a guess."""
    im = Image.open(io.BytesIO(data))
    im.load()
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))  # transparency becomes white
        bg.paste(im, mask=im.split()[-1])
        im = bg
    elif im.mode != "RGB":
        im = im.convert("RGB")
    return im.size[0], im.size[1], [list(px) for px in im.getdata()]


def hexify(data: bytes) -> str:
    return data.hex()


def tiff(mode: str, size, pixels) -> bytes:
    """An uncompressed TIFF of `mode` with the given pixels (Pillow's own
    writer; TIFF's default compression is none)."""
    im = Image.new(mode, size)
    im.putdata(pixels)
    out = io.BytesIO()
    im.save(out, format="TIFF")
    data = out.getvalue()
    # The goldens must be of what the port decodes: check the round trip
    # (the decoded pixels, before normalize's composite).
    def flat(p):
        return tuple(p) if isinstance(p, (tuple, list)) else (p,)

    back = Image.open(io.BytesIO(data))
    assert [flat(p) for p in back.getdata()] == [flat(p) for p in pixels], mode
    return data


def vision_refusal(data: bytes) -> str:
    """The `ValueError` text `serve/engine/vision.py::Vision._converted`
    gives for `data`, from the reference checkout in `$BASALT_REF`."""
    import os
    import sys

    ref = os.environ.get("BASALT_REF")
    if not ref:
        raise RuntimeError("BASALT_REF is not set: it must name the Basalt checkout")
    if ref not in sys.path:
        sys.path.insert(0, ref)
    from serve.engine.vision import Vision

    try:
        Vision._converted(data)
    except ValueError as error:
        return str(error)
    raise AssertionError("Vision._converted accepted data it should refuse")


def pfm(magic: str, width: int, rows: list[list[float]], little_endian: bool) -> bytes:
    """A PFM of `rows` in logical top-to-bottom order, stored bottom-to-top
    as the format requires. The scale's sign picks the byte order: negative
    little-endian, positive big-endian. `Pf` (grey) is the magic Pillow's
    PPM plugin decodes; `PF` is built only for the refusal cases, which
    Pillow refuses."""
    import struct

    scale = -1.0 if little_endian else 1.0
    out = f"{magic}\n{width} {len(rows)}\n{scale}\n".encode()
    fmt = "<f" if little_endian else ">f"
    for row in reversed(rows):
        out += b"".join(struct.pack(fmt, value) for value in row)
    return out


def quadrants(width: int = 24, height: int = 16) -> Image.Image:
    """Four flat-color quadrants, non-square so the orientations that swap
    dimensions (5-8) show it: every Orientation transform moves the quadrants
    to a place no JPEG artifact can confuse, and flat colors keep the lossy
    decode close to the source for the generator's own cross-check."""
    im = Image.new("RGB", (width, height))
    px = im.load()
    half_x, half_y = width // 2, height // 2
    for y in range(height):
        for x in range(width):
            px[x, y] = (
                (255, 0, 0) if x < half_x and y < half_y
                else (0, 255, 0) if x >= half_x and y < half_y
                else (0, 0, 255) if x < half_x
                else (255, 255, 0)
            )
    return im


# The mapping `ImageOps.exif_transpose` applies (`serve/engine/vision.py::Vision._converted`), as the
# transpose methods of the PIL constants it looks up (Pillow's exif.py).
METHODS = {
    2: Image.FLIP_LEFT_RIGHT,
    3: Image.ROTATE_180,
    4: Image.FLIP_TOP_BOTTOM,
    5: Image.TRANSPOSE,
    6: Image.ROTATE_270,
    7: Image.TRANSVERSE,
    8: Image.ROTATE_90,
}


def verify_mapping_losslessly() -> None:
    """`exif_transpose(im)` == `im.transpose(METHODS[tag])` for every tag, on a
    lossless PNG carrying an eXIf chunk: the mapping the Rust port encodes."""
    im = Image.new("RGB", (4, 2))
    px = im.load()
    for y in range(2):
        for x in range(4):
            px[x, y] = (x * 60 + 3, y * 120 + 7, 200 - x * 10 - y * 5)
    for tag, method in METHODS.items():
        exif = Image.Exif()
        exif[0x0112] = tag
        out = io.BytesIO()
        im.save(out, format="PNG", exif=exif)
        out.seek(0)
        opened = Image.open(out)
        assert opened.getexif().get(0x0112) == tag
        turned = ImageOps.exif_transpose(opened)
        assert [list(p) for p in turned.getdata()] == [list(p) for p in im.transpose(method).getdata()], tag


def jpeg_case(tag: int | None) -> dict:
    """A quadrant JPEG stored with EXIF Orientation `tag` (None: no tag at all).
    The expected pixels are the reference's own normalized output; the Rust test
    checks the dimensions exactly and its own pixels against the same JPEG
    decoded by its own decoder (JPEG is lossy, so exact cross-implementation
    pixel equality is impossible here - the generator asserts the reference's
    output is within `tolerance` of the mapping applied to its decode)."""
    im = quadrants()
    exif = Image.Exif()
    if tag is not None:
        exif[0x0112] = tag
    out = io.BytesIO()
    im.save(out, format="JPEG", exif=exif)
    data = out.getvalue()
    w, h, pixels = converted_pixels(data)
    expected_size = (im.size[1], im.size[0]) if tag in (5, 6, 7, 8) else im.size
    assert (w, h) == expected_size, tag
    case = {
        "name": "jpeg_plain" if tag is None else f"jpeg_exif{tag}",
        "input_hex": hexify(data),
        "out_w": w,
        "out_h": h,
        # The reference's normalized pixels, for the loose cross-check only.
        "pixels": pixels,
        "tolerance": 6,
    }
    if tag is None:
        # No tag: `serve/engine/vision.py::Vision.normalize` passes the JPEG through untouched.
        case["passthrough"] = True
    return case


def main() -> None:
    verify_mapping_losslessly()
    cases = []

    # Lossless formats the port decodes: exact pixel goldens.
    rgb = [(3, 7, 200), (63, 7, 190), (123, 7, 180), (183, 7, 170),
           (3, 127, 195), (63, 127, 185), (123, 127, 175), (183, 127, 165)]
    cases.append({"name": "tiff_rgb", "input_hex": hexify(tiff("RGB", (4, 2), rgb)),
                  **dict(zip(("out_w", "out_h", "pixels"), converted_pixels(tiff("RGB", (4, 2), rgb)))),
                  "tolerance": 0})
    # RGBA: the white-composite of `serve/engine/vision.py::Vision._converted`, every alpha that
    # straddles the blend's rounding.
    rgba = [(200, 100, 10, a) for a in (0, 1, 63, 64, 127, 128, 191, 192, 254, 255)]
    rgba += [(10, 200, 100, a) for a in (0, 85, 170, 255)]
    data = tiff("RGBA", (7, 2), rgba)
    w, h, pixels = converted_pixels(data)
    cases.append({"name": "tiff_rgba", "input_hex": hexify(data), "out_w": w, "out_h": h,
                  "pixels": pixels, "tolerance": 0})
    # No LA golden: Pillow writes an LA TIFF in a form the `tiff` crate reads
    # as an unknown color type, and every LA-bearing format this port decodes
    # differently (PNG/BMP/GIF pass through undecoded; WEBP/TGA carry RGBA,
    # below) - so Python's `im.mode == "LA"` branch (`serve/engine/vision.py::Vision._converted`) has no
    # reachable counterpart here. The composite itself is proven by the RGBA
    # cases.
    # L: grayscale, no alpha - the plain convert("RGB") path.
    data = tiff("L", (4, 1), [0, 85, 170, 255])
    w, h, pixels = converted_pixels(data)
    cases.append({"name": "tiff_l", "input_hex": hexify(data), "out_w": w, "out_h": h,
                  "pixels": pixels, "tolerance": 0})
    # TIFF with EXIF Orientation: Pillow's TIFF decoder applies the orientation
    # at load (`TiffImagePlugin` 1371) and strips the tag, so `exif_transpose`
    # is a no-op and the golden is the turned image. The `image` crate does NOT
    # apply it, so the port reads the IFD0 orientation itself; this golden pins
    # that the two agree (orientation 6 turns the quadrants and swaps size).
    im = quadrants()
    exif = Image.Exif()
    exif[0x0112] = 6
    out = io.BytesIO()
    im.save(out, format="TIFF", exif=exif)
    data = out.getvalue()
    w, h, pixels = converted_pixels(data)
    assert (w, h) == (im.size[1], im.size[0]), "tiff_exif6 turned size"
    cases.append({"name": "tiff_exif6", "input_hex": hexify(data), "out_w": w, "out_h": h,
                  "pixels": pixels, "tolerance": 0})
    # PPM (Pillow's "PPM", `serve/engine/vision.py::PILLOW_FORMATS`): the pnm codec.
    im = Image.new("RGB", (2, 2))
    im.putdata([(1, 2, 3), (250, 251, 252), (13, 14, 15), (200, 100, 50)])
    out = io.BytesIO()
    im.save(out, format="PPM")
    data = out.getvalue()
    w, h, pixels = converted_pixels(data)
    cases.append({"name": "ppm_p6", "input_hex": hexify(data), "out_w": w, "out_h": h,
                  "pixels": pixels, "tolerance": 0})
    # PFM (`Pf`, Pillow's PPM plugin's float format): the `F` mode image
    # converted to RGB - fractions truncate, negatives and out-of-range
    # values clamp. Little- and big-endian (the scale's sign).
    data = pfm("Pf", 3, [[0.0, 128.0, 255.0], [300.0, -5.0, 0.5]], True)
    w, h, pixels = converted_pixels(data)
    cases.append({"name": "pfm_grey_le", "input_hex": hexify(data), "out_w": w, "out_h": h,
                  "pixels": pixels, "tolerance": 0})
    data = pfm("Pf", 2, [[10.5, 20.9], [254.5, -1.0]], False)
    w, h, pixels = converted_pixels(data)
    cases.append({"name": "pfm_grey_be", "input_hex": hexify(data), "out_w": w, "out_h": h,
                  "pixels": pixels, "tolerance": 0})
    # A comment line in the header: `_read_token` skips it, so a valid
    # file with one decodes like any other.
    data = pfm("Pf", 1, [[128.0]], True).replace(b"Pf\n", b"Pf\n# comment\n", 1)
    w, h, pixels = converted_pixels(data)
    cases.append({"name": "pfm_comment_header", "input_hex": hexify(data), "out_w": w, "out_h": h,
                  "pixels": pixels, "tolerance": 0})
    # `PF` (RGB): Pillow's PPM plugin has no `PF` entry (only `Pf`), so
    # `Vision._converted` refuses a valid `PF` file. Record its refusal,
    # not pixels.
    for name, little_endian in (("pfm_rgb_le", True), ("pfm_rgb_be", False)):
        rows = [[255.0, 128.0, 0.0, 300.0, -10.0, 12.5], [0.5, 255.0, 255.0, 0.0, 0.0, 0.0]]
        data = pfm("PF", 2, rows, little_endian)
        cases.append({"name": name, "input_hex": hexify(data), "error": vision_refusal(data)})
    # PFM (`Pf`) header and truncation errors, recorded from
    # `Vision._converted` (`vision_refusal`), not written by hand:
    # `PIL/PpmImagePlugin.py::PpmImageFile._open` / `_read_token` raise
    # `ValueError` for header failures, which `_converted` re-raises raw,
    # while `PIL/ImageFile.py::ImageFile.load`'s truncation `OSError` is
    # wrapped. The scale is read before the size check, so a bad scale
    # wins over a non-positive dimension.
    pfm_errors = [
        ("pfm_error_eof_header", b"Pf\n1"),
        ("pfm_error_scale_zero", b"Pf\n1 1\n0\n"),
        ("pfm_error_bad_int", b"Pf\nx 1\n-1\n"),
        ("pfm_error_bad_float", b"Pf\n1 1\nabc\n"),
        ("pfm_error_truncated_partial_row", b"Pf\n3 3\n-1\n" + bytes(30)),
        ("pfm_error_scale_before_zero_size", b"Pf\n0 1\nabc\n"),
        ("pfm_error_scale_before_negative_size", b"Pf\n-1 1\nnan\n"),
        # A non-positive size with a valid scale: `ImageFile.__init__`'s
        # check after `_open` refuses it as unidentified.
        ("pfm_error_zero_size_valid_scale", b"Pf\n0 1\n-1\n"),
        # A comment line in the header is skipped by `_read_token`; the
        # bad token after it is still the error Python gives.
        ("pfm_error_comment_then_bad_int", b"Pf\n# comment\nx 1\n-1\n"),
        ("pfm_error_token_too_long", b"Pf\n12345678901 1\n-1\n" + bytes(4)),
        ("pfm_error_empty_token_eof", b"Pf\n1 1\n"),
        ("pfm_error_one_row_short", b"Pf\n3 3\n-1\n" + bytes(24)),
        ("pfm_error_shorter_than_one_row", b"Pf\n3 3\n-1\n" + bytes(5)),
    ]
    for name, data in pfm_errors:
        cases.append({"name": name, "input_hex": hexify(data), "error": vision_refusal(data)})
    # PAM (`P7`): no Pillow plugin decodes it, so `Vision._converted`
    # refuses it - recorded from Python, as the PFM refusals above.
    data = (b"P7\nWIDTH 1\nHEIGHT 1\nDEPTH 3\nMAXVAL 255\nTUPLTYPE RGB\nENDHDR\n"
            + bytes([10, 20, 30]))
    cases.append({"name": "pam_p7", "input_hex": hexify(data), "error": vision_refusal(data)})
    # TGA: the tga codec, opaque and with alpha (the composite path).
    im = Image.new("RGB", (3, 2))
    im.putdata([(9, 8, 7), (250, 251, 252), (13, 14, 15), (200, 100, 50), (0, 0, 0), (64, 128, 192)])
    out = io.BytesIO()
    im.save(out, format="TGA")
    data = out.getvalue()
    w, h, pixels = converted_pixels(data)
    cases.append({"name": "tga", "input_hex": hexify(data), "out_w": w, "out_h": h,
                  "pixels": pixels, "tolerance": 0})
    rgba_tga = [(200, 100, 10, 0), (10, 200, 100, 64), (128, 128, 128, 128),
                (255, 0, 0, 192), (0, 255, 0, 255), (0, 0, 255, 254)]
    im = Image.new("RGBA", (3, 2))
    im.putdata(rgba_tga)
    out = io.BytesIO()
    im.save(out, format="TGA")
    data = out.getvalue()
    w, h, pixels = converted_pixels(data)
    cases.append({"name": "tga_rgba", "input_hex": hexify(data), "out_w": w, "out_h": h,
                  "pixels": pixels, "tolerance": 0})
    # WEBP, lossless: the webp codec. Only when this Pillow writes it losslessly
    # and reads the pixels back unchanged (the goldens must be exact).
    if "WEBP" in Image.OPEN:
        im = Image.new("RGB", (3, 2))
        im.putdata([(9, 8, 7), (250, 251, 252), (13, 14, 15), (200, 100, 50), (0, 0, 0), (64, 128, 192)])
        out = io.BytesIO()
        im.save(out, format="WEBP", lossless=True)
        data = out.getvalue()
        try:
            w, h, pixels = converted_pixels(data)
        except Exception:  # noqa: BLE001 - a Pillow that will not read it back: no golden
            pixels = None
        if pixels == [list(p) for p in im.getdata()]:
            cases.append({"name": "webp", "input_hex": hexify(data), "out_w": w, "out_h": h,
                          "pixels": pixels, "tolerance": 0})
        # WEBP lossless with EXIF Orientation: the WebP decoder does NOT apply
        # it, so `exif_transpose` turns it from the EXIF chunk's IFD0 (the review
        # finding). The port reads the same chunk; this golden pins agreement
        # (orientation 6 turns the quadrants and swaps size).
        im = quadrants()
        exif = Image.Exif()
        exif[0x0112] = 6
        out = io.BytesIO()
        im.save(out, format="WEBP", lossless=True, exif=exif)
        data = out.getvalue()
        try:
            w, h, pixels = converted_pixels(data)
        except Exception:  # noqa: BLE001 - a Pillow that will not read it back: no golden
            pixels = None
        if pixels is not None and (w, h) == (im.size[1], im.size[0]):
            cases.append({"name": "webp_exif6", "input_hex": hexify(data), "out_w": w, "out_h": h,
                          "pixels": pixels, "tolerance": 0})

    # JPEG: EXIF Orientation structure cases (the mapping is pinned losslessly
    # above; these pin the scan + transpose end to end).
    cases.append(jpeg_case(None))
    for tag in range(2, 9):
        cases.append(jpeg_case(tag))
    # Orientation 1: present but upright - passes through (`serve/engine/vision.py::Vision.normalize`).
    im = quadrants()
    exif = Image.Exif()
    exif[0x0112] = 1
    out = io.BytesIO()
    im.save(out, format="JPEG", exif=exif)
    cases.append({"name": "jpeg_exif1", "input_hex": hexify(out.getvalue()),
                  "passthrough": True})

    passthrough = {}
    # Real PNG/BMP/GIF/JPEG bytes: normalize returns them unchanged
    # (`serve/engine/vision.py::Vision.normalize`), so the goldens are the inputs themselves.
    im = Image.new("RGB", (1, 1), (9, 8, 7))
    out = io.BytesIO()
    im.save(out, format="PNG")
    passthrough["png"] = hexify(out.getvalue())
    out = io.BytesIO()
    im.save(out, format="BMP")
    passthrough["bmp"] = hexify(out.getvalue())
    out = io.BytesIO()
    Image.new("P", (1, 1)).save(out, format="GIF")
    passthrough["gif"] = hexify(out.getvalue())
    out = io.BytesIO()
    im.save(out, format="JPEG")
    passthrough["jpeg"] = hexify(out.getvalue())

    doc = {
        "generated_by": "tools/vision_fixtures.py",
        "pillow": Image.__version__,
        "cases": cases,
        "passthrough": passthrough,
    }
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {len(cases)} cases)")


if __name__ == "__main__":
    main()