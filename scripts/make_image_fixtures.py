#!/usr/bin/env python3
"""Writes the image decoder's fixtures (docs/plans/multimodal.md, step 5).

    scripts/make_image_fixtures.py [out-dir]

Default out-dir: crates/frink-models/tests/fixtures/images. Each file is
decoded by frink (`frink_models::mmproj::image`) and by libmtmd's own
decoder (`tools/oracle/image_rgb.c`, Wuffs at the pin); the second's
bytes are the goldens (`<name>.rgb.ppm`, `tools/oracle/goldens.tsv`).

The PNGs are written here with the standard library, so every colour
type and bit depth is the one asked for: a paletted file with a tRNS
chunk, 16-bit RGBA, grey, grey with alpha, 16-bit grey, Adam7-interlaced
RGB, a 4-bit palette, and tRNS colour keys on grey and 16-bit RGB.
`small.png`, `large.png`, `wide.png`, `grid.png` and `tall.png` are the
multimodal fixtures `mmproj_images/*.ppm` stored losslessly, so the CLI
can be held to the library's step 4 and 8 decodes with a format the CLI
decodes.

The JPEGs come from libjpeg-turbo's `cjpeg` (on PATH), so they are what
a camera or a browser writes: baseline at 4:2:0, 4:2:2 and 4:4:4, a
progressive 4:2:0 and 4:2:2, greyscale, and a baseline with restart
markers. The source picture is odd-sized (37 by 29), so partial MCUs
and the upsampler's right and bottom edges are exercised, and holds
gradients, hard colour edges and noise, so the chroma upsampling and the
IDCT's rounding are both visible in the bytes.
"""

import os
import struct
import subprocess
import sys
import tempfile
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "crates/frink-models/tests/fixtures")
W, H = 37, 29


def lcg(seed):
    while True:
        seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
        yield seed >> 16


def picture():
    """Rows of (r, g, b) bytes."""
    rnd = lcg(7)
    rows = []
    for y in range(H):
        row = []
        for x in range(W):
            if x < 12:
                r, g, b = x * 21, y * 8, 255 - x * 10  # gradients
            elif x < 24:
                # hard edges between saturated colours
                r, g, b = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)][((x // 3) + (y // 4)) % 4]
            else:
                n = next(rnd)
                r, g, b = n & 255, (n >> 3) & 255, (x * 7 + y * 5) & 255  # noise
            row.append((r, g, b))
        rows.append(row)
    return rows


def chunk(kind, data):
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def png(width, height, depth, colour, scanlines, extra=b"", interlace=0):
    """`scanlines` is the filtered image data (filter byte 0 per row),
    for every Adam7 pass in order when interlaced."""
    ihdr = struct.pack(">IIBBBBB", width, height, depth, colour, 0, 0, interlace)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + extra
        + chunk(b"IDAT", zlib.compress(scanlines, 9))
        + chunk(b"IEND", b"")
    )


def rows_bytes(rows, pixel):
    return b"".join(b"\x00" + b"".join(pixel(p) for p in row) for row in rows)


ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]


def adam7(rows, pixel):
    out = b""
    for x0, y0, dx, dy in ADAM7:
        sub = [row[x0::dx] for row in rows[y0::dy]]
        if sub and sub[0]:
            out += rows_bytes(sub, pixel)
    return out


def pack_bits(indices, depth):
    out, acc, n = bytearray(), 0, 0
    for i in indices:
        acc = (acc << depth) | i
        n += depth
        if n == 8:
            out.append(acc)
            acc, n = 0, 0
    if n:
        out.append(acc << (8 - n))
    return bytes(out)


def write_pngs(out, pic):
    def grey(p):
        return (p[0] * 77 + p[1] * 150 + p[2] * 29) >> 8

    files = {}
    files["rgb.png"] = png(W, H, 8, 2, rows_bytes(pic, bytes))
    files["rgb_adam7.png"] = png(W, H, 8, 2, adam7(pic, bytes), interlace=1)

    # 16-bit RGBA: every channel's low byte nonzero and differing from the
    # high byte, so a decoder that rounds instead of keeping the high byte
    # (or reads the bytes swapped) is seen; alpha varies, including 0.
    def rgba16(p, x=[0]):
        x[0] += 1
        a = (x[0] * 2311) & 0xFFFF
        return struct.pack(">HHHH", p[0] * 257 ^ 0x80, p[1] * 257 ^ 0x7F, p[2] * 257 ^ 0xC1, a)

    files["rgba16.png"] = png(W, H, 16, 6, rows_bytes(pic, rgba16))

    files["grey.png"] = png(W, H, 8, 0, rows_bytes(pic, lambda p: bytes([grey(p)])))
    files["grey16.png"] = png(W, H, 16, 0, rows_bytes(pic, lambda p: struct.pack(">H", grey(p) * 257 ^ 0xA5)))
    files["grey_alpha.png"] = png(
        W, H, 8, 4, rows_bytes(pic, lambda p: bytes([grey(p), (p[0] + p[2]) & 255]))
    )

    # tRNS colour keys on grey and 16-bit RGB: Wuffs makes the keyed
    # pixels black (the key is alpha 0 through a premultiplied form);
    # and an 8-bit RGBA whose alpha is 0 in places, whose colour Wuffs
    # keeps.
    files["grey_trns.png"] = png(
        W, H, 8, 0, rows_bytes(pic, lambda p: bytes([p[0]])), chunk(b"tRNS", struct.pack(">H", 255))
    )
    files["rgb_trns16.png"] = png(
        W,
        H,
        16,
        2,
        rows_bytes(pic, lambda p: struct.pack(">HHH", p[0] * 257, p[1] * 257, p[2] * 257)),
        chunk(b"tRNS", struct.pack(">HHH", 65535, 0, 0)),
    )
    files["rgba_alpha0.png"] = png(W, H, 8, 6, rows_bytes(pic, lambda p: bytes(p) + bytes([p[0] & 3])))

    # 8-bit palette with tRNS: the 256 colours are a quantisation of the
    # picture (3-3-2 bits), and alpha is dropped by both decoders.
    palette = [((i >> 5) * 255 // 7, ((i >> 2) & 7) * 255 // 7, (i & 3) * 85) for i in range(256)]
    plte = chunk(b"PLTE", b"".join(bytes(c) for c in palette))
    trns = chunk(b"tRNS", bytes((i * 37) & 255 for i in range(256)))
    index = lambda p: (p[0] >> 5) << 5 | (p[1] >> 5) << 2 | p[2] >> 6
    files["palette.png"] = png(W, H, 8, 3, rows_bytes(pic, lambda p: bytes([index(p)])), plte + trns)

    # 4-bit palette: rows packed two pixels a byte, the last byte padded.
    pal16 = [(i * 17, 255 - i * 17, (i * 53) & 255) for i in range(16)]
    plte16 = chunk(b"PLTE", b"".join(bytes(c) for c in pal16))
    data = b"".join(b"\x00" + pack_bits([(p[0] ^ p[1]) >> 4 for p in row], 4) for row in pic)
    files["palette4.png"] = png(W, H, 4, 3, data, plte16)

    for name, data in files.items():
        with open(os.path.join(out, name), "wb") as f:
            f.write(data)


def read_ppm(path):
    data = open(path, "rb").read()
    fields, i = [], 0
    while len(fields) < 4:
        while data[i : i + 1].isspace():
            i += 1
        j = i
        while not data[j : j + 1].isspace():
            j += 1
        fields.append(data[i:j])
        i = j
    assert fields[0] == b"P6" and fields[3] == b"255"
    w, h = int(fields[1]), int(fields[2])
    px = data[i + 1 :]
    return [[tuple(px[(y * w + x) * 3 : (y * w + x) * 3 + 3]) for x in range(w)] for y in range(h)]


def write_jpegs(out, pic):
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "pic.ppm")
        with open(src, "wb") as f:
            f.write(b"P6\n%d %d\n255\n" % (W, H) + b"".join(bytes(p) for row in pic for p in row))
        jobs = {
            "baseline_420.jpg": ["-sample", "2x2"],
            "baseline_422.jpg": ["-sample", "2x1"],
            "baseline_444.jpg": ["-sample", "1x1"],
            "progressive_420.jpg": ["-progressive", "-sample", "2x2"],
            "progressive_422.jpg": ["-progressive", "-sample", "2x1"],
            "grey.jpg": ["-grayscale"],
            "restart_420.jpg": ["-sample", "2x2", "-restart", "1B"],
        }
        for name, args in jobs.items():
            subprocess.run(
                ["cjpeg", "-quality", "85", "-optimize"] + args + ["-outfile", os.path.join(out, name), src],
                check=True,
            )


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(FIXTURES, "images")
    os.makedirs(out, exist_ok=True)
    pic = picture()
    write_pngs(out, pic)
    write_jpegs(out, pic)
    for name in ("small", "large", "wide", "grid", "tall", "strip"):
        pic = read_ppm(os.path.join(FIXTURES, f"mmproj_images/{name}.ppm"))
        with open(os.path.join(out, f"{name}.png"), "wb") as f:
            f.write(png(len(pic[0]), len(pic), 8, 2, rows_bytes(pic, bytes)))


if __name__ == "__main__":
    main()
