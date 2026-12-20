#!/usr/bin/env python3
"""Send one JPEG using the gw-server TCP protocol. This file is standalone."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import socket
import struct
import sys
import time


TUNNEL = ("127.0.0.1", 25487)
REVIEW_ID = "OrinReviewCam0001"


# Adapted from gw-master/tests/terminal_loop.py and libs/protocol.
def _entry(value):
    for _ in range(8):
        value = (value >> 1) ^ (0xA001 if value & 1 else 0)
    return value


_TABLE = tuple(map(_entry, range(256)))


def crc(data):
    value = 0xFFFF
    for byte in data:
        value = (value >> 8) ^ _TABLE[(value ^ byte) & 255]
    return struct.pack("<H", value)


def frame(device, kind, packet, payload, seq=0):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{17}", device):
        raise ValueError("GW_CMD_ID must be 17 ASCII letters, digits, '-' or '_'")
    body = struct.pack("<H17sBBB", 27 + len(payload), device.encode(),
                       kind, packet, seq & 255) + payload
    return b"\xa5\x5a" + body + crc(body) + b"\x96"


def _read(sock, size):
    data = bytearray()
    while len(data) < size:
        part = sock.recv(size - len(data))
        if not part:
            raise ConnectionError("peer closed before the complete frame")
        data.extend(part)
    return bytes(data)


def receive(sock, kind, packet=None, size=None):
    head = _read(sock, 4)
    sync, length = struct.unpack("<HH", head)
    if sync != 0x5AA5 or not 27 <= length <= 2048 or (size and length != size):
        raise ValueError("bad frame header or length")
    data = head + _read(sock, length - 4)
    if data[-1] != 0x96 or crc(data[2:-3]) != data[-3:-1]:
        raise ValueError("bad frame CRC or terminator")
    if data[21] != kind or (packet is not None and data[22] != packet):
        raise ValueError("unexpected frame %02X/%02X" % (data[21], data[22]))
    return data


def heartbeat(sock, device):
    sock.sendall(frame(device, 9, 0xE6, struct.pack("<I", int(time.time()))))
    receive(sock, 10, 0xE6, 31)


def send_file(sock, device, channel, data):
    # B351 uses a big-endian count; F0 uses little-endian fields and an
    # extra empty tail when the byte count is a multiple of 1024.
    count = len(data) // 1024 + 1
    if not data or count > 65535:
        raise ValueError("file size must be 1..67107839 bytes")
    start = struct.pack(">BH", channel, count) + struct.pack("<I4x", 1)
    sock.sendall(frame(device, 5, 0xEF, start))
    if receive(sock, 6, 0xEF, 28)[24] != 0xFF:
        raise PermissionError("B352 refused transfer")
    for i in range(count):
        offset = i * 1024
        header = struct.pack("<BHHII", channel, count, i, 3, offset)
        sock.sendall(frame(device, 5, 0xF0, header + data[offset:offset+1024], i))
    digest = hashlib.md5(data).hexdigest().encode("ascii")  # V1 wire checksum only
    end = struct.pack("<BI32s8x", channel, int(time.time()), digest)
    sock.sendall(frame(device, 5, 0xF1, end, 0x80))
    # The station replies with its own static ID and channel 1, not an echo.
    if receive(sock, 6, 0xF2, 38)[25:27] != b"\0\0":
        raise OSError("B38 reported missing packets")


def endpoint(host=None, port=None):
    # Only a completely unspecified destination may use the local SSH tunnel.
    if host is None:
        host = os.getenv("GW_HOST")
    if port is None:
        port = os.getenv("GW_PORT")
    if host is None and port is None:
        return TUNNEL
    if (not isinstance(host, str) or not host.strip() or host != host.strip() or
            not re.fullmatch(r"[0-9]{1,5}", str(port)) or not 1 <= int(port) <= 65535):
        raise ValueError("set both GW_HOST and GW_PORT (1..65535)")
    return host, int(port)


def upload_image(path, channel=1, *, host=None, port=None, device=None, timeout=10):
    """Return bytes acknowledged by B38; raise ValueError/OSError on failure."""
    host, port = endpoint(host, port)
    if device is None:
        device = os.getenv("GW_CMD_ID", REVIEW_ID)
    if channel not in range(1, 7) or not 0 < timeout <= 300:
        raise ValueError("invalid channel (1..6) or timeout (0..300 seconds)")
    image = Path(path)
    if not image.is_file() or not 0 < image.stat().st_size < 65535 * 1024:
        raise ValueError("expected a non-empty JPEG smaller than 65535 KiB")
    data = image.read_bytes()
    if not data.startswith(b"\xff\xd8\xff") or not data.endswith(b"\xff\xd9"):
        raise ValueError("expected a complete JPEG; export inference output as .jpg")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{17}", device):
        raise ValueError("invalid GW_CMD_ID: expected 17 ASCII characters")
    try:
        sock = socket.create_connection((host, port), timeout=timeout)
    except OSError as exc:
        hint = "check local SSH tunnel 127.0.0.1:25487" if (host, port) == TUNNEL else "check GW_HOST/GW_PORT"
        raise ConnectionError("{}: {}".format(hint, exc)) from exc
    with sock:
        heartbeat(sock, device)
        send_file(sock, device, channel, data)
    return len(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--channel", type=int, choices=range(1, 7), default=1)
    parser.add_argument("--host", help="GW_HOST; without either setting: local SSH tunnel")
    parser.add_argument("--port", type=int, help="GW_PORT; tunnel port 25487")
    parser.add_argument("--device", "--cmd-id", help="GW_CMD_ID or " + REVIEW_ID)
    parser.add_argument("--timeout", type=float, default=10)
    args = parser.parse_args()
    try:
        size = upload_image(**vars(args))
    except (OSError, ValueError) as exc:
        print("upload failed:", exc, file=sys.stderr)
        return 1
    print("B38 OK: channel={} bytes={}".format(args.channel, size))
    return 0


if __name__ == "__main__":
    sys.exit(main())
