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
  int8_control  control, not ZVD: blocks of 64, 255 levels (scale = max/127).
              Must give almost the same perplexity as F16; proves this script is correct.
  tau60       Vladimir's scheme from zvd-over-llamacpp.yml (22 Dec): per block of 64,
              tau = 60th percentile of |w|; |w| <= tau -> 0; others -> +-tau or +-max
              (whichever is nearer). Reconstructed exactly as in his script (best case:
              the ZVD kernel itself multiplies by {+-1, +-2} * max/2, not by tau/max).
  twostage    Vladimir's two-stage scheme from 13.12_zvd_qwen25_honest_duel.cpp (28 Dec):
              per block of 64: stage 1 = zero gate tau1 = max(52th-percentile |w|, 0.69*rms),
              levels {+-1,+-2} * s1 with 3 Lloyd-Max passes for s1; stage 2 = the residual
              w - s1*w1 quantized to {-2..2} * (0.34*s1), dropped when it has < 18 active cells
              or its "Egyptian" energy < 96. Weight = s1*w1 + 0.34*s1*w2. Size counted with
              his storage layout (fan masks, Horner triplet bytes, pilots, Kirchhoff sums,
              float scale per block, row offsets).
  lloyd_s1    stage 1 of twostage only (to see what stage 2 adds).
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
    if mode == "int8_control":
        b = w.reshape(rows, cols // 64, 64)
        ref = np.max(np.abs(b), axis=2, keepdims=True)
        s = np.where(ref > 1e-8, ref / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.round(b / s), -127, 127).astype(np.int8)
        return q.reshape(rows, cols), np.repeat(s, 64, axis=2).reshape(rows, cols)
    if mode == "tau60":
        b = w.reshape(rows, cols // 64, 64)
        a = np.abs(b)
        tau = np.quantile(a, 0.60, axis=2, keepdims=True)
        mx = np.max(a, axis=2, keepdims=True)
        span = np.maximum(mx - tau, 1e-8)
        mag = np.where(a > tau, 1.0 + np.round(np.clip((a - tau) / span, 0.0, 1.0)), 0.0)
        q = (np.sign(b) * mag).astype(np.int8)
        rec = np.where(q == 0, 0.0, np.sign(q) * (tau + (np.abs(q) - 1.0) * span)).astype(np.float32)
        ones = np.ones_like(rec)
        # return reconstruction as "scale" with q = +-1 so that q * s == rec
        return np.sign(q).astype(np.int8).reshape(rows, cols) * 0 + q.reshape(rows, cols), \
            np.where(q == 0, ones, rec / np.where(q == 0, 1, q)).reshape(rows, cols)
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
    if mode in ("twostage", "lloyd_s1"):
        q, rec, nbits = two_stage(w, with_stage2=(mode == "twostage"))
        pentary.last_bits = nbits
        return q, rec  # rec is the full reconstruction; caller multiplies by 1 (see main)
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


def _lround_pos(x):
    # std::lround for non-negative values (half away from zero)
    return np.floor(x + 0.5)


def two_stage(w, with_stage2=True):
    """Exact numpy port of the quantizer in 13.12_zvd_qwen25_honest_duel.cpp.
    Returns (stage-1 levels int8, reconstruction float32, storage bits)."""
    rows, cols = w.shape
    if cols % 64:
        raise ValueError(f"cols={cols} is not a multiple of 64")
    b = w.reshape(rows, cols // 64, 64).astype(np.float32)
    a = np.abs(b)
    rms = np.sqrt(np.sum(b.astype(np.float64) ** 2, axis=2, keepdims=True) / 64.0)
    k = int(64 * 0.52)  # nth_element index used by quantile_abs_ratio
    q_tau = np.partition(a, k, axis=2)[:, :, k:k + 1]
    tau1 = np.maximum(q_tau, (0.69 * rms).astype(np.float32))
    s1 = np.where(rms > 0, rms / 1.15, 1e-8)
    active1 = a > tau1
    a64 = a.astype(np.float64)
    for _ in range(3):
        inv = 1.0 / np.maximum(s1, 1e-12)
        mag = np.where(active1, np.clip(_lround_pos(a64 * inv), 1, 2), 0.0)
        num = np.sum(a64 * mag, axis=2, keepdims=True)
        den = np.sum(mag * mag, axis=2, keepdims=True)
        s1 = np.where(den > 0, np.maximum(num / np.where(den > 0, den, 1), 1e-12), s1)
    # levels of the last pass (computed with s1 before its final update, as in the C++ loop)
    w1 = (np.sign(b) * mag).astype(np.int8)
    sc1 = np.maximum(s1, 1e-8).astype(np.float32)
    rec = sc1 * w1.astype(np.float32)
    bytes_q = 7 + 1 + 2 + 4  # S1 fan masks, pilot, Kirchhoff int16, float scale
    trip = w1[:, :, :63].reshape(rows, cols // 64, 21, 3)
    s1_stream = np.count_nonzero(np.any(trip != 0, axis=3), axis=2)
    total_bytes = float(np.sum(s1_stream)) + bytes_q * rows * (cols // 64)
    if with_stage2:
        step = np.maximum(sc1 * np.float32(0.34), np.float32(1e-8))
        res = b - sc1 * w1.astype(np.float32)
        ar = np.abs(res)
        act2 = ar > 0.5 * step
        units = _lround_pos(ar.astype(np.float64) / step)
        mag2 = np.where(act2, np.clip(units, 1, 2), 0.0)
        energy = np.sum(np.where(act2, np.minimum(units, 1024), 0), axis=2, keepdims=True).astype(np.uint64)
        n_act = np.sum(act2, axis=2, keepdims=True).astype(np.uint64)
        e2 = n_act * np.uint64(4)
        hi, lo = np.maximum(energy, e2), np.minimum(energy, e2)
        egypt = np.maximum(hi + (lo >> np.uint64(1)), (hi * np.uint64(7) + lo * np.uint64(5)) >> np.uint64(3))
        keep = (n_act >= 18) & (egypt >= 96)
        w2 = np.where(keep, np.sign(res) * mag2, 0).astype(np.int8)
        rec = rec + step * w2.astype(np.float32)
        trip2 = w2[:, :, :63].reshape(rows, cols // 64, 21, 3)
        s2_stream = np.count_nonzero(np.any(trip2 != 0, axis=3), axis=2)
        total_bytes += float(np.sum(s2_stream)) + (7 + 1 + 2) * rows * (cols // 64)
        pentary.stage2_fraction = getattr(pentary, "stage2_fraction", []) + [float(np.mean(keep))]
    total_bytes += rows * (4 + 4 + 4)  # two uint32 stream offsets + int32 row sum
    return w1.reshape(rows, cols), rec.reshape(rows, cols), total_bytes * 8


def lgz4_bits(q, mode):
    rows, cols = q.shape
    nnz_row = np.count_nonzero(q, axis=1)
    mask_bytes = rows * ((cols + 63) // 64) * 8
    code_bytes = int(np.sum((2 * nnz_row + 7) // 8))
    row_bytes = rows * (8 + 4)
    scale_bytes = (rows * cols // 64) * 2 if mode != "row_mse" else rows * 2
    if mode == "tau60":
        scale_bytes *= 2  # tau and max per block
    return (mask_bytes + code_bytes + row_bytes + scale_bytes) * 8, int(nnz_row.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="F16 (or BF16/F32) GGUF")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--mode", required=True, choices=["int8_control", "blk64_max", "blk64_p995", "tau60", "row_mse",
                                                      "twostage", "lloyd_s1"])
    ap.add_argument("--stats", required=True, help="output JSON with size/sparsity/cosine")
    ap.add_argument("--llama-dir", default=os.environ.get("LLAMA_DIR", "llama.cpp"))
    ap.add_argument("--only", default="", help="regex: change only tensors whose name matches (default: all linear)")
    a = ap.parse_args()
    only = re.compile(a.only) if a.only else None

    gguf = import_gguf(a.llama_dir)
    t0 = time.time()
    shutil.copyfile(a.src, a.dst)
    reader = gguf.GGUFReader(a.dst, "r+")

    tot_elems = tot_bits = tot_nnz = 0
    dot = n_w = n_r = 0.0
    n_t = 0
    for t in reader.tensors:
        if not LINEAR.match(t.name) or (only and not only.search(t.name)):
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
        rec = s if a.mode in ("twostage", "lloyd_s1") else q.astype(np.float32) * s
        dot += float(np.sum(w.astype(np.float64) * rec))
        n_w += float(np.sum(w.astype(np.float64) ** 2))
        n_r += float(np.sum(rec.astype(np.float64) ** 2))
        if a.mode in ("twostage", "lloyd_s1"):
            bits, nnz = pentary.last_bits, int(np.count_nonzero(rec))
        else:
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
        "stage2_kept_fraction": float(np.mean(pentary.stage2_fraction)) if getattr(pentary, "stage2_fraction", None) else None,
    }
    with open(a.stats, "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
