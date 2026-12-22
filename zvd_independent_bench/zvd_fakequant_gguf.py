#!/usr/bin/env python3
"""
Replace the linear-layer weights of an F16 GGUF model with ZVD pentary weights
{-2, -1, 0, +1, +2} * scale, so that llama.cpp can measure the model quality
(perplexity) that the ZVD format would deliver.

ZVD computes exactly on the pentary values, so this "fake quantization" gives the
same model as ZVD would, with activations kept in full precision (in ZVD's favour).

Modes
  blk64_max   scale per block of 64 weights = max|w| / 2
              (as in Vladimir's overlay-roofline-bench.yml: ~52% zeros, cos ~0.927)
  blk64_p995  scale per block of 64 = 99.5th percentile of |w| / 2
              (as in Vladimir's zvd-over-llamacpp.yml)
  row_mse     one scale per row, chosen to minimise the squared error.
              This is the only variant the current ZVD kernel can compute without
              changes, because the kernel does not apply per-block scales.

Only blk.N.{attn_q,attn_k,attn_v,attn_output,ffn_gate,ffn_up,ffn_down}.weight are
changed; embeddings, output head and norms stay as they are.

Size accounting (bits per weight of the linear layers), following ZVD's own LGZ-4
layout: 1 bit mask per weight (rows padded to 64), 2 bits per non-zero weight
(rounded up to a byte per row), 8 bytes row offset + 4 bytes row sum per row,
plus fp16 scales (one per 64 weights or one per row).
"""
import argparse
import json
import os
import re
import shutil
import sys
import time

import numpy as np

LINEAR = re.compile(r"^blk\.(\d+)\.(attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)\.weight$")


def import_gguf(llama_dir):
    sys.path.insert(0, os.path.join(llama_dir, "gguf-py"))
    import gguf  # noqa: E402
    return gguf


def pentary(w, mode):
    """w: float32 [rows, cols]. Returns (q int8 [rows, cols], scales broadcastable to w)."""
    rows, cols = w.shape
    if mode in ("blk64_max", "blk64_p995"):
        if cols % 64:
            raise ValueError(f"cols={cols} is not a multiple of 64")
        b = w.reshape(rows, cols // 64, 64)
        if mode == "blk64_max":
            ref = np.max(np.abs(b), axis=2, keepdims=True)
        else:
            ref = np.percentile(np.abs(b), 99.5, axis=2, keepdims=True)
        s = np.where(ref > 1e-8, ref / 2.0, 1.0).astype(np.float32)
        q = np.clip(np.round(b / s), -2, 2).astype(np.int8)
        return q.reshape(rows, cols), np.repeat(s, 64, axis=2).reshape(rows, cols)
    if mode == "row_mse":
        mx = np.max(np.abs(w), axis=1, keepdims=True)
        mx = np.where(mx > 1e-8, mx, 1.0)
        best_err = np.full((rows, 1), np.inf, dtype=np.float64)
        best_s = mx / 2.0
        for f in np.linspace(0.02, 1.0, 50):
            s = mx * (f / 2.0)
            q = np.clip(np.round(w / s), -2, 2)
            err = np.sum((w - q * s) ** 2, axis=1, keepdims=True)
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_s = np.where(better, s, best_s)
        q = np.clip(np.round(w / best_s), -2, 2).astype(np.int8)
        return q, np.broadcast_to(best_s.astype(np.float32), w.shape)
    raise ValueError(mode)


def lgz4_bits(q, mode):
    rows, cols = q.shape
    nnz_row = np.count_nonzero(q, axis=1)
    mask_bytes = rows * ((cols + 63) // 64) * 8
    code_bytes = int(np.sum((2 * nnz_row + 7) // 8))
    row_bytes = rows * (8 + 4)
    scale_bytes = (rows * cols // 64) * 2 if mode.startswith("blk64") else rows * 2
    return (mask_bytes + code_bytes + row_bytes + scale_bytes) * 8, int(nnz_row.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="F16 (or BF16/F32) GGUF")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--mode", required=True, choices=["blk64_max", "blk64_p995", "row_mse"])
    ap.add_argument("--stats", required=True, help="output JSON with size/sparsity/cosine")
    ap.add_argument("--llama-dir", default=os.environ.get("LLAMA_DIR", "llama.cpp"))
    a = ap.parse_args()

    gguf = import_gguf(a.llama_dir)
    t0 = time.time()
    shutil.copyfile(a.src, a.dst)
    reader = gguf.GGUFReader(a.dst, "r+")

    tot_elems = tot_bits = tot_nnz = 0
    dot = n_w = n_r = 0.0
    n_t = 0
    for t in reader.tensors:
        if not LINEAR.match(t.name):
            continue
        tt = gguf.GGMLQuantizationType(int(t.tensor_type))
        cols, rows = int(t.shape[0]), int(t.shape[1])
        if tt == gguf.GGMLQuantizationType.F16:
            data = t.data.view(np.float16).reshape(rows, cols)
            w = data.astype(np.float32)
        elif tt == gguf.GGMLQuantizationType.F32:
            data = t.data.view(np.float32).reshape(rows, cols)
            w = data.copy()
        elif tt == gguf.GGMLQuantizationType.BF16:
            data = t.data.view(np.uint16).reshape(rows, cols)
            w = (data.astype(np.uint32) << 16).view(np.float32)
        else:
            sys.exit(f"{t.name}: tensor type {tt.name} not supported, convert the model with --outtype f16")

        q, s = pentary(w, a.mode)
        rec = q.astype(np.float32) * s
        dot += float(np.sum(w.astype(np.float64) * rec))
        n_w += float(np.sum(w.astype(np.float64) ** 2))
        n_r += float(np.sum(rec.astype(np.float64) ** 2))
        bits, nnz = lgz4_bits(q, a.mode)
        tot_bits += bits
        tot_nnz += nnz
        tot_elems += rows * cols
        n_t += 1

        if tt == gguf.GGMLQuantizationType.F16:
            data[...] = rec.astype(np.float16)
        elif tt == gguf.GGMLQuantizationType.F32:
            data[...] = rec
        else:
            r32 = rec.astype(np.float32).view(np.uint32)
            data[...] = ((r32 + 0x7FFF + ((r32 >> 16) & 1)) >> 16).astype(np.uint16)

    if n_t == 0:
        sys.exit("no linear tensors found")
    reader.data.flush()
    stats = {
        "mode": a.mode,
        "tensors": n_t,
        "linear_weights": tot_elems,
        "zero_fraction": 1.0 - tot_nnz / tot_elems,
        "cosine_similarity": dot / np.sqrt(n_w * n_r),
        "lgz4_bits_per_weight": tot_bits / tot_elems,
        "seconds": time.time() - t0,
    }
    with open(a.stats, "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
