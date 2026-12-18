#!/usr/bin/env python3
"""Synthetic test for heartcodec-scalar-encoder quantization (T7).

Builds a tiny GGUF with the scalar-encoder conv layout (3-D .weight kernels
[k, in, out]), runs the quantize tool to Q8_0, and checks that:
  - a 3-D kernel whose k*in is block-aligned becomes a 2-D Q8_0 tensor
    [k*in, out] with heartmula.original_shape.<name> = "k,in,out";
  - the dequantized values keep the 3-D contiguous element order;
  - a kernel whose k*in is NOT block-aligned stays 3-D F16;
  - 1-D tensors stay F32, 2-D .weight matrices quantize as before;
  - the output file is smaller than the input.
Usage: test-heartmula-quant-scalar.py [path/to/quantize]
"""

import os
import struct
import subprocess
import sys
import tempfile

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
ALIGN = 32


def pad(buf):
    while len(buf) % ALIGN:
        buf += b"\0"


def gguf_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def build_gguf(path, arch, tensors):
    """tensors: list of (name, dims, type, raw_bytes)."""
    kv = [
        ("general.architecture", GGUF_TYPE_STRING, gguf_str(arch)),
        ("general.alignment", GGUF_TYPE_UINT32, struct.pack("<I", ALIGN)),
        ("general.file_type", GGUF_TYPE_UINT32, struct.pack("<I", 0)),
        ("heartmula.component", GGUF_TYPE_STRING, gguf_str("scalar-encoder")),
    ]
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, typ, val in kv:
        out += gguf_str(key) + struct.pack("<I", typ) + val
    offsets = []
    cur = 0
    data = bytearray()
    for name, dims, typ, raw in tensors:
        pad(data)
        cur = len(data)
        offsets.append(cur)
        data += raw
    for (name, dims, typ, raw), off in zip(tensors, offsets):
        out += gguf_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", typ, off)
    pad(out)
    out += data
    pad(out)
    with open(path, "wb") as f:
        f.write(out)


def parse_gguf(path):
    b = open(path, "rb").read()
    assert b[:4] == b"GGUF", "bad magic"
    pos = 4
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", b, pos)
    pos += 20
    meta = {}
    for _ in range(n_kv):
        (klen,) = struct.unpack_from("<Q", b, pos)
        pos += 8
        key = b[pos:pos + klen].decode()
        pos += klen
        (typ,) = struct.unpack_from("<I", b, pos)
        pos += 4
        if typ == GGUF_TYPE_STRING:
            (vlen,) = struct.unpack_from("<Q", b, pos)
            pos += 8
            val = b[pos:pos + vlen].decode()
            pos += vlen
        elif typ == GGUF_TYPE_UINT32:
            (val,) = struct.unpack_from("<I", b, pos)
            pos += 4
        else:
            raise AssertionError(f"unsupported metadata type {typ}")
        meta[key] = val
    infos = []
    for _ in range(n_tensors):
        (nlen,) = struct.unpack_from("<Q", b, pos)
        pos += 8
        name = b[pos:pos + nlen].decode()
        pos += nlen
        (nd,) = struct.unpack_from("<I", b, pos)
        pos += 4
        dims = list(struct.unpack_from(f"<{nd}Q", b, pos))
        pos += 8 * nd
        typ, off = struct.unpack_from("<IQ", b, pos)
        pos += 12
        infos.append({"name": name, "dims": dims, "type": typ, "offset": off})
    while pos % ALIGN:
        pos += 1
    data_start = pos
    out = {}
    for info in infos:
        start = data_start + info["offset"]
        if info["type"] == GGML_TYPE_F16:
            n = 1
            for d in info["dims"]:
                n *= d
            nbytes = n * 2
        elif info["type"] == GGML_TYPE_F32:
            n = 1
            for d in info["dims"]:
                n *= d
            nbytes = n * 4
        elif info["type"] == GGML_TYPE_Q8_0:
            rows = info["dims"][1] if len(info["dims"]) > 1 else 1
            nbytes = rows * (info["dims"][0] // 32) * 34
        else:
            raise AssertionError(f"unexpected tensor type {info['type']} for {info['name']}")
        out[info["name"]] = {**info, "raw": b[start:start + nbytes]}
    return meta, out


def dequant_q8_0_rows(raw, n_cols):
    """Return floats in row-major order; n_cols is a multiple of 32."""
    vals = []
    pos = 0
    n_blocks = n_cols // 32
    while pos < len(raw):
        for _ in range(n_blocks):
            (d,) = struct.unpack_from("<e", raw, pos)
            qs = struct.unpack_from("<32b", raw, pos + 2)
            vals.extend(q * d for q in qs)
            pos += 34
    return vals


def main():
    quantize = os.path.abspath(sys.argv[1] if len(sys.argv) > 1
                               else os.path.join(os.path.dirname(__file__), "..", "build", "quantize"))
    if not os.path.exists(quantize):
        raise SystemExit(f"quantize binary not found: {quantize}")

    f32 = lambda xs: struct.pack(f"<{len(xs)}f", *xs)
    f16 = lambda xs: struct.pack(f"<{len(xs)}e", *xs)

    # 3-D [k=7, in=64, out=32]: k*in=448 is Q8_0-block aligned (14 blocks).
    conv0 = [(i * 37 % 201 - 100) * 0.01 for i in range(7 * 64 * 32)]
    # 3-D [k=7, in=3, out=32]: k*in=21 is NOT block aligned; must stay F16.
    conv1 = [(i * 11 % 41 - 20) * 0.01 for i in range(7 * 3 * 32)]
    norm = [(i - 16) * 0.05 for i in range(32)]
    # 2-D [in=64, out=32]: the pre-existing rule (Q8_0 on 2-D .weight).
    proj = [(i * 7 % 97 - 48) * 0.01 for i in range(64 * 32)]

    tensors = [
        ("scalar_model.encoder.conv0.weight", [7, 64, 32], GGML_TYPE_F16, f16(conv0)),
        ("scalar_model.encoder.conv1.weight", [7, 3, 32], GGML_TYPE_F16, f16(conv1)),
        ("scalar_model.encoder.norm.weight", [32], GGML_TYPE_F32, f32(norm)),
        ("scalar_model.encoder.proj.weight", [64, 32], GGML_TYPE_F16, f16(proj)),
    ]
    with tempfile.TemporaryDirectory(prefix="hm-quant-scalar-") as td:
        inp = os.path.join(td, "in.gguf")
        out = os.path.join(td, "out.gguf")
        build_gguf(inp, "heartcodec-scalar-encoder", tensors)
        r = subprocess.run([quantize, inp, out, "Q8_0"], capture_output=True, text=True)
        if r.returncode != 0:
            raise AssertionError(f"quantize failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")
        meta, t = parse_gguf(out)
        assert meta.get("general.architecture") == "heartcodec-scalar-encoder"

        c0 = t["scalar_model.encoder.conv0.weight"]
        assert c0["type"] == GGML_TYPE_Q8_0, c0
        assert c0["dims"] == [448, 32], c0
        shape_key = "heartmula.original_shape.scalar_model.encoder.conv0.weight"
        assert meta.get(shape_key) == "7,64,32", meta.get(shape_key)
        # Values keep the original [k, in, out] contiguous order.
        got = dequant_q8_0_rows(c0["raw"], 448)
        assert len(got) == len(conv0)
        max_abs = max(abs(x) for x in conv0)
        err = max(abs(a - b) for a, b in zip(got, conv0))
        assert err <= 0.02 * max(1.0, max_abs), f"Q8_0 error too large: {err}"

        c1 = t["scalar_model.encoder.conv1.weight"]
        assert c1["type"] == GGML_TYPE_F16, c1
        assert c1["dims"] == [7, 3, 32], c1
        assert "heartmula.original_shape.scalar_model.encoder.conv1.weight" not in meta

        n = t["scalar_model.encoder.norm.weight"]
        assert n["type"] == GGML_TYPE_F32 and n["dims"] == [32], n

        p = t["scalar_model.encoder.proj.weight"]
        assert p["type"] == GGML_TYPE_Q8_0 and p["dims"] == [64, 32], p
        assert "heartmula.original_shape.scalar_model.encoder.proj.weight" not in meta

        in_size = os.path.getsize(inp)
        out_size = os.path.getsize(out)
        assert out_size < in_size, f"Q8_0 output not smaller: {out_size} >= {in_size}"

    print("PASS: scalar-encoder 3-D conv flattens to 2-D Q8_0 and restores its shape")
    print("PASS: unaligned conv stays 3-D F16, 1-D stays F32, 2-D quantizes as before")
    print(f"PASS: synthetic Q8_0 file smaller ({out_size} < {in_size} bytes)")


if __name__ == "__main__":
    main()
