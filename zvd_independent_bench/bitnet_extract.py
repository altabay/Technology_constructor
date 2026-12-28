#!/usr/bin/env python3
"""
Extract ALL linear layers of microsoft/bitnet-b1.58-2B-4T as ternary int8 matrices.

The checkpoint stores each linear weight packed 4 values per byte, shape [out/4, in],
value = code - 1 (codes 0, 1, 2 -> -1, 0, +1), plus one bf16 weight_scale per tensor.
Unpacking follows the reference implementation in Hugging Face transformers
(integrations/bitnet.py, unpack_weights): row block i of the output holds bits 2i..2i+1.

Output bank (little endian):
  magic "BNK2", uint32 count
  per matrix: char name[48], uint32 rows, uint32 cols, float32 scale
  then the int8 data of every matrix in the same order, row-major [rows, cols].

Every matrix keeps its real shape (q/o 2560x2560, k/v 640x2560, gate/up 6912x2560,
down 2560x6912), 30 layers x 7 = 210 matrices.
"""
import argparse
import json
import struct
import sys

import numpy as np

PROJ = [("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"), ("self_attn", "o_proj"),
        ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj")]


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--safetensors", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=30)
    a = ap.parse_args()

    hdr, base = read_header(a.safetensors)
    raw = np.memmap(a.safetensors, dtype=np.uint8, mode="r")

    def tensor(name):
        t = hdr[name]
        s, e = t["data_offsets"]
        return t, raw[base + s: base + e]

    metas, blobs = [], []
    zeros = total = 0
    for layer in range(a.layers):
        for grp, proj in PROJ:
            key = f"model.layers.{layer}.{grp}.{proj}.weight"
            if key not in hdr:
                sys.exit(f"missing {key}")
            t, buf = tensor(key)
            if t["dtype"] != "U8":
                sys.exit(f"{key}: expected packed U8, got {t['dtype']}")
            pr, cols = t["shape"]
            packed = buf.reshape(pr, cols)
            mat = np.empty((pr * 4, cols), dtype=np.int8)
            for i in range(4):
                mat[i * pr:(i + 1) * pr] = ((packed >> (2 * i)) & 3).astype(np.int8) - 1
            if mat.min() < -1 or mat.max() > 1:
                sys.exit(f"{key}: code 3 found, unexpected packing")
            st, sbuf = tensor(key + "_scale")
            if st["dtype"] == "BF16":
                scale = float((np.frombuffer(sbuf.tobytes(), np.uint16).astype(np.uint32) << 16).view(np.float32)[0])
            else:
                scale = float(np.frombuffer(sbuf.tobytes(), np.float32)[0])
            name = f"blk.{layer}.{proj}".encode()[:47]
            metas.append((name, mat.shape[0], mat.shape[1], scale))
            blobs.append(mat)
            zeros += int(np.count_nonzero(mat == 0))
            total += mat.size

    with open(a.out, "wb") as f:
        f.write(b"BNK2" + struct.pack("<I", len(metas)))
        for name, r, c, s in metas:
            f.write(name.ljust(48, b"\0") + struct.pack("<IIf", r, c, s))
        for m in blobs:
            f.write(np.ascontiguousarray(m).tobytes())
    shapes = sorted({(r, c) for _, r, c, _ in metas})
    print(json.dumps({"matrices": len(metas), "weights": total, "zero_fraction": zeros / total,
                      "shapes": shapes}))


if __name__ == "__main__":
    main()
