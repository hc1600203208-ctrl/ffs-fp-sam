#!/usr/bin/env python3
"""Ground-side SUD1/SCT1 smoke test; only the Python standard library is needed."""

import argparse
import pathlib
import socket
import struct
import sys
import time
import zlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "app"))
import sct_protocol as sct  # noqa: E402
import udp_wire as wire  # noqa: E402


def check_png(data, width, height):
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("invalid PNG signature")
    offset = 8
    compressed = bytearray()
    dimensions = None
    ended = False
    while offset + 12 <= len(data):
        length = struct.unpack_from(">I", data, offset)[0]
        end = offset + 12 + length
        if end > len(data):
            raise ValueError("truncated PNG chunk")
        kind = data[offset + 4:offset + 8]
        body = data[offset + 8:offset + 8 + length]
        expected = struct.unpack_from(">I", data, offset + 8 + length)[0]
        if zlib.crc32(kind + body) != expected:
            raise ValueError("PNG chunk CRC mismatch")
        if kind == b"IHDR":
            dimensions = struct.unpack_from(">IIBBBBB", body)
        elif kind == b"IDAT":
            compressed.extend(body)
        elif kind == b"IEND":
            ended = True
            offset = end
            break
        offset = end
    if not ended or offset != len(data) or dimensions != (2 * width, height, 8, 2, 0, 0, 0):
        raise ValueError("unexpected PNG dimensions or format")
    raw = zlib.decompress(compressed)
    stride = 2 * width * 3 + 1
    if len(raw) != height * stride or any(raw[row * stride] != 0 for row in range(height)):
        raise ValueError("unexpected PNG scanline layout")
    if not any(any(raw[row * stride + 1:(row + 1) * stride]) for row in range(height)):
        raise ValueError("rendered image is completely black")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", help="satellite IPv4 address")
    parser.add_argument("port", type=int, help="satellite UDP control port")
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--calibration", default="calibration.txt")
    parser.add_argument("--mesh", action="append", dest="meshes",
                        help="OBJ path relative to satellite assets; repeat for each object")
    parser.add_argument("--require-contiguous", action="store_true",
                        help="fail if any frame number is skipped")
    args = parser.parse_args()
    if args.frames < 1 or not 0 < args.fps <= 1000 or not 1 <= args.port <= 65535:
        parser.error("frames, fps or port out of range")
    meshes = args.meshes or ["meshes/0/textured_mesh.obj", "meshes/1/textured_mesh.obj"]
    objects = []
    for index, mesh in enumerate(meshes):
        pose = (index * .16, 0, .8, 0, 0, 0)
        amplitude = (.02, .01, 0, 0, 0, 5 + index)
        frequency = (.3 + index * .1, .5 + index * .1, 0, 0, 0, .4 + index * .1)
        objects.append((f"verify-{index}", mesh, pose, amplitude, frequency))
    peer = (args.host, args.port)
    receiver = wire.Reassembler()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 * 1024 * 1024)
    sock.bind(("0.0.0.0", 0))
    sock.settimeout(.5)
    request_id = time.time_ns() & 0xFFFFFFFF

    def command(kind, payload=b""):
        nonlocal request_id
        request_id = (request_id + 1) & 0xFFFFFFFF
        message = sct.command(kind, request_id, payload)
        for _ in range(3):
            for packet in wire.encode(wire.CONTROL, request_id, 0, message):
                sock.sendto(packet, peer)
            until = time.monotonic() + 2
            while time.monotonic() < until:
                try:
                    packet, address = sock.recvfrom(2048)
                except socket.timeout:
                    continue
                assembled = receiver.push(packet, address)
                if assembled and assembled[0] == wire.ACK:
                    ack_id, status, detail = sct.parse_ack(assembled[3])
                    if ack_id == request_id:
                        if status:
                            raise RuntimeError(f"control {kind} rejected: {detail}")
                        return
        raise TimeoutError(f"no ACK for control {kind}")

    started = False
    try:
        command(3)
        config = sct.configuration(args.width, args.height, args.fps, 5_000_000,
                                   args.calibration, objects)
        command(1, config)
        command(2)
        started = True
        began = time.monotonic()
        deadline = began + max(15, args.frames / args.fps * 3 + 5)
        pending = {}
        complete = []
        positions = set()
        while len(complete) < args.frames and time.monotonic() < deadline:
            try:
                packet, address = sock.recvfrom(2048)
            except socket.timeout:
                continue
            message = receiver.push(packet, address)
            if not message or message[0] not in (wire.TRUTH, wire.STEREO_PNG):
                continue
            kind, frame_id, stamp, payload = message
            entry = pending.setdefault(frame_id, {})
            entry[kind] = (stamp, payload)
            if len(entry) != 2:
                continue
            truth_stamp, truth = entry[wire.TRUTH]
            png_stamp, png = entry[wire.STEREO_PNG]
            if truth_stamp != png_stamp:
                raise ValueError(f"frame {frame_id}: timestamp mismatch")
            count = struct.unpack_from("<H", truth)[0]
            if count != len(objects) or len(truth) != 2 + count * 56:
                raise ValueError(f"frame {frame_id}: invalid truth data")
            check_png(png, args.width, args.height)
            positions.add(round(struct.unpack_from("<d", truth, 2)[0], 5))
            complete.append(frame_id)
            del pending[frame_id]
            if len(complete) % 10 == 0:
                print(f"received {len(complete)} frames; last id={frame_id}; PNG={len(png)} bytes")
            receiver.expire()
        elapsed = time.monotonic() - began
        if len(complete) != args.frames:
            raise TimeoutError(f"received {len(complete)}/{args.frames} complete frames in {elapsed:.1f}s")
        if args.frames > 1 and len(positions) < 2:
            raise ValueError("ground-truth position did not change")
        gaps = complete[-1] - complete[0] + 1 - len(complete)
        if args.require_contiguous and gaps:
            raise ValueError(f"received {len(complete)} frames with {gaps} skipped frame ids")
        print(f"PASS: {len(complete)} stereo/truth frames in {elapsed:.2f}s; skipped ids={gaps}")
    finally:
        if started:
            try:
                command(3)
            except (OSError, TimeoutError) as error:
                print(f"STOP warning: {error}", file=sys.stderr)
        sock.close()


if __name__ == "__main__":
    main()
