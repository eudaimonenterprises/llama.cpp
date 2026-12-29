"""Dump the xclbin table of contents and, optionally, the raw payload of a section."""

import struct
import sys


def toc(data):
    magic, swap, file_len, header_len, cache_addr, cache_size, version = struct.unpack_from(
        "<QQQIIII", data, 0
    )
    print("magic=0x%x swap=%d file_len=%d header_len=%d version=%d" % (
        magic,
        swap,
        file_len,
        header_len,
        version,
    ))
    uuid = data[40:56]
    print("uuid=" + "-".join(
        [
            "%02x%02x%02x%02x" % tuple(uuid[0:4]),
            "%02x%02x" % tuple(uuid[4:6]),
            "%02x%02x" % tuple(uuid[6:8]),
            "%02x%02x" % tuple(uuid[8:10]),
            "%02x%02x%02x%02x%02x%02x" % tuple(uuid[10:16]),
        ]
    ))
    toc_off, toc_size = struct.unpack_from("<QQ", data, 72)
    print("toc_off=%d toc_size=%d n=%f" % (toc_off, toc_size, toc_size / 1032.0))
    n_entries = toc_size // 1032
    out = []
    for i in range(n_entries):
        off = toc_off + i * 1032
        name = data[off : off + 16].split(b"\0")[0].decode(errors="replace")
        ver = data[off + 16 : off + 32].split(b"\0")[0].decode(errors="replace")
        size, kind, pad, foff = struct.unpack_from("<QIIQ", data, off + 32)
        out.append((name, ver, kind, size, foff))
        print("  %-24s ver=%-38s kind=%3d  size=%7d  off=0x%08x" % (name, ver, kind, size, foff))
    return out


if __name__ == "__main__":
    p = sys.argv[1]
    data = open(p, "rb").read()
    entries = toc(data)
    if len(sys.argv) > 2:
        want = sys.argv[2]
        for name, ver, kind, size, foff in entries:
            if name == want or ver == want:
                sys.stdout.buffer.write(data[foff : foff + size])
