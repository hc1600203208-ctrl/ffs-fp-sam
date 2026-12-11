#!/usr/bin/env python3
"""Prepare OBJ textures for the CUDA-only runtime using Python's standard library."""
import argparse
import shutil
import struct
import zlib
from pathlib import Path


def decode_png(path):
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"not a PNG: {path}")
    offset, compressed, width, height, color = 8, bytearray(), 0, 0, 0
    while offset + 12 <= len(data):
        length = struct.unpack_from(">I", data, offset)[0]
        kind = data[offset + 4:offset + 8]
        body = data[offset + 8:offset + 8 + length]
        crc = struct.unpack_from(">I", data, offset + 8 + length)[0]
        if zlib.crc32(kind + body) != crc:
            raise ValueError(f"PNG CRC mismatch: {path}")
        offset += 12 + length
        if kind == b"IHDR":
            width, height, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", body)
            if depth != 8 or color not in (2, 6) or compression or filtering or interlace:
                raise ValueError(f"PNG must be non-interlaced RGB8 or RGBA8: {path}")
        elif kind == b"IDAT":
            compressed.extend(body)
        elif kind == b"IEND":
            break
    if not width or not height:
        raise ValueError(f"missing PNG dimensions: {path}")
    channels = 3 if color == 2 else 4
    stride = width * channels
    raw = zlib.decompress(compressed)
    if len(raw) != height * (stride + 1):
        raise ValueError(f"invalid PNG payload length: {path}")
    rgb = bytearray(width * height * 3)
    previous = bytearray(stride)
    for y in range(height):
        start = y * (stride + 1)
        mode = raw[start]
        scan = bytearray(raw[start + 1:start + 1 + stride])
        if mode > 4:
            raise ValueError(f"unsupported PNG filter: {mode}")
        for x in range(stride):
            left = scan[x - channels] if x >= channels else 0
            up = previous[x]
            upper_left = previous[x - channels] if x >= channels else 0
            if mode == 1:
                scan[x] = (scan[x] + left) & 255
            elif mode == 2:
                scan[x] = (scan[x] + up) & 255
            elif mode == 3:
                scan[x] = (scan[x] + ((left + up) // 2)) & 255
            elif mode == 4:
                p = left + up - upper_left
                distances = (abs(p - left), abs(p - up), abs(p - upper_left))
                predictor = (left, up, upper_left)[distances.index(min(distances))]
                scan[x] = (scan[x] + predictor) & 255
        for x in range(width):
            rgb[(y * width + x) * 3:(y * width + x + 1) * 3] = scan[x * channels:x * channels + 3]
        previous = scan
    return width, height, rgb


def prepare(source, output):
    if output.exists():
        raise FileExistsError(f"output already exists; remove it explicitly: {output}")
    shutil.copytree(source, output)
    converted = 0
    for png in output.rglob("*.png"):
        width, height, rgb = decode_png(png)
        (png.parent / (png.name + ".ppm")).write_bytes(f"P6\n{width} {height}\n255\n".encode() + rgb)
        converted += 1
    print(f"prepared {converted} RGB textures in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="assets/ from the existing satellite bundle")
    parser.add_argument("--output", type=Path, required=True, help="new CUDA bundle assets/")
    args = parser.parse_args()
    prepare(args.source.resolve(), args.output.resolve())
