"""Generate D:\\ReelvynARC\\assets\\app_icon.png and D:\\ReelvynARC\\build\\reelvyn.ico from the new RA desktop icon.

Preserves D:\\ReelvynARC\\logo.png completely untouched for video watermark rendering.
"""
from __future__ import annotations

import io
import os
import struct
import numpy as np
from PIL import Image, ImageDraw


def _encode_dib_entry(im_rgba: Image.Image) -> bytes:
    """Encodes an RGBA image as a Win32 32-bit BGRA BMP/DIB icon entry with 1-bpp AND mask."""
    w, h = im_rgba.size
    rgba = np.asarray(im_rgba.convert("RGBA"), dtype=np.uint8)
    # DIB XOR mask rows are bottom-up BGRA
    bgra = rgba[:, :, [2, 1, 0, 3]]
    xor_bytes = np.flipud(bgra).tobytes()

    # 1-bpp AND mask rows are bottom-up, padded to 4-byte DWORD boundaries (1 = transparent)
    row_bytes = ((w + 31) // 32) * 4
    and_rows = []
    alpha_flip = np.flipud(rgba[:, :, 3])
    for y in range(h):
        row = bytearray(row_bytes)
        for x in range(w):
            if alpha_flip[y, x] == 0:
                row[x // 8] |= (0x80 >> (x % 8))
        and_rows.append(bytes(row))
    and_bytes = b"".join(and_rows)

    header = struct.pack(
        "<IIIHHIIIIII",
        40,        # biSize
        w,         # biWidth
        h * 2,     # biHeight (XOR + AND masks)
        1,         # biPlanes
        32,        # biBitCount
        0,         # biCompression (BI_RGB)
        len(xor_bytes) + len(and_bytes),
        0, 0, 0, 0,
    )
    return header + xor_bytes + and_bytes


def _save_win32_ico(im_rgba: Image.Image, dst_path: str) -> None:
    """Writes a Microsoft Win32 / Inno Setup compatible hybrid ICO:
    32-bit uncompressed BGRA DIBs for 16..128 and PNG for 256x256.
    """
    sizes = [16, 24, 32, 48, 64, 128, 256]
    payloads: list[tuple[int, int, bytes]] = []
    for sz in sizes:
        resized = im_rgba.resize((sz, sz), Image.Resampling.LANCZOS).convert("RGBA")
        if sz >= 256:
            buf = io.BytesIO()
            resized.save(buf, format="PNG")
            payloads.append((sz, sz, buf.getvalue()))
        else:
            payloads.append((sz, sz, _encode_dib_entry(resized)))

    header = struct.pack("<HHH", 0, 1, len(payloads))
    offset = 6 + 16 * len(payloads)
    entries = []
    blobs = []
    for w, h, data in payloads:
        ew = 0 if w >= 256 else w
        eh = 0 if h >= 256 else h
        entries.append(struct.pack("<BBBBHHII", ew, eh, 0, 0, 1, 32, len(data), offset))
        blobs.append(data)
        offset += len(data)

    with open(dst_path, "wb") as f:
        f.write(header + b"".join(entries) + b"".join(blobs))


def _build_squircle_icon(src_path: str, size: int = 512) -> Image.Image:
    im = Image.open(src_path).convert("RGB")
    arr = np.asarray(im)
    # Detect bright RA squircle bounds against outer black padding
    lum = arr.max(axis=2)
    mask = lum > 14
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        sq = im.resize((size, size), Image.Resampling.LANCZOS).convert("RGBA")
    else:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        w, h = x1 - x0, y1 - y0
        side = max(w, h)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        half = side // 2
        cropped = im.crop((
            max(0, cx - half),
            max(0, cy - half),
            min(im.width, cx + half),
            min(im.height, cy + half),
        ))
        # Pad symmetrically to exact square if near edge
        sq_pad = Image.new("RGB", (side, side), (0, 0, 0))
        sq_pad.paste(cropped, ((side - cropped.width) // 2, (side - cropped.height) // 2))
        sq = sq_pad.resize((size, size), Image.Resampling.LANCZOS).convert("RGBA")

    # Apply 4x supersampled anti-aliased rounded-squircle alpha mask for clean corners
    ss = size * 4
    alpha = Image.new("L", (ss, ss), 0)
    draw = ImageDraw.Draw(alpha)
    radius = int(round(ss * 0.225))
    draw.rounded_rectangle((4, 4, ss - 5, ss - 5), radius=radius, fill=255)
    alpha_sm = alpha.resize((size, size), Image.Resampling.LANCZOS)
    sq.putalpha(alpha_sm)
    return sq


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    ra_src = os.path.join(root, "assets", "ra_icon_source.jpg")
    app_png = os.path.join(root, "assets", "app_icon.png")
    ico_dst = os.path.join(here, "reelvyn.ico")

    if os.path.isfile(ra_src):
        icon_im = _build_squircle_icon(ra_src, size=512)
        os.makedirs(os.path.dirname(app_png), exist_ok=True)
        icon_im.save(app_png, format="PNG")
    elif os.path.isfile(app_png):
        icon_im = Image.open(app_png).convert("RGBA")
    else:
        raise FileNotFoundError(f"Missing RA app icon source: {ra_src}")

    _save_win32_ico(icon_im, ico_dst)
    print(f"Generated {app_png} ({os.path.getsize(app_png)} bytes) and {ico_dst} ({os.path.getsize(ico_dst)} bytes)")


if __name__ == "__main__":
    main()
