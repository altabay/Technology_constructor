#!/usr/bin/env python3
"""Builds cognitive_prompts_1024.bin in the ZVDP v2 format of Vladimir's zvd-e2e-real-duel.yml
(same generator: sources, filters, buckets, order, seed 20261229) and e2e_prompts.json with the
same records in readable form.

Since his commit 100a706 (29 Dec) his generator takes BoolQ from Hugging Face: the first 200 rows
of google/boolq, validation split (via datasets-server). We take the same 200 rows from the same
split's parquet file, which has the same rows in the same order.

Usage: e2e_prompts.py --out-dir DIR
"""
import argparse
import io
import json
import os
import random
import re
import struct
import sys
import urllib.request

MAGIC_V2 = 0x5A564432
COUNT = 1024
MAX_TEXT_LEN = 512
MAX_ANS_LEN = 32
SCALE_FIXED = 10000
FAILED = []


def fetch_lines(urls, limit=900):
    rows = []
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if line:
                        rows.append(json.loads(line))
                    if len(rows) >= limit:
                        return rows
        except Exception as exc:
            print(f"[WARN] Source failed ({url}): {exc}", file=sys.stderr)
            FAILED.append(url)
    return rows


def fetch_boolq_api(limit=200):
    """Same request as fetch_boolq_hf() in his workflow (datasets-server, two pages of 100)."""
    rows = []
    for offset in (0, 100):
        length = min(100, max(0, limit - len(rows)))
        if length <= 0:
            break
        url = ("https://datasets-server.huggingface.co/rows"
               f"?dataset=google%2Fboolq&config=default&split=validation&offset={offset}&length={length}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
            for item in payload.get("rows", []):
                if isinstance(item, dict) and isinstance(item.get("row"), dict):
                    rows.append(item["row"])
                    if len(rows) >= limit:
                        return rows
        except Exception as exc:
            print(f"[WARN] BoolQ HF API failed (offset={offset}): {exc}", file=sys.stderr)
            FAILED.append(url)
    return rows


def fetch_boolq_hf(limit):
    import pyarrow.parquet as pq
    rows = []
    for split in ("validation", "train"):
        url = f"https://huggingface.co/datasets/google/boolq/resolve/main/data/{split}-00000-of-00001.parquet"
        data = urllib.request.urlopen(url, timeout=60).read()
        for r in pq.read_table(io.BytesIO(data)).to_pylist():
            rows.append(r)
            if len(rows) >= limit:
                return rows
    return rows


def parse_gsm8k_answer(ans_text):
    m = re.search(r"####\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)", ans_text or "")
    if not m:
        return 0, b""
    canon = m.group(1).replace(",", "").strip()
    try:
        val_fixed = int(round(float(canon) * SCALE_FIXED))
    except Exception:
        val_fixed = 0
    return val_fixed, canon.encode("utf-8")[:MAX_ANS_LEN]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    gsm8k_rows = fetch_lines([
        "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
        "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
    ], limit=600)
    boolq_rows = fetch_boolq_api(200)  # exactly his request since 100a706
    boolq_source = "huggingface datasets-server, google/boolq validation, first 200 rows (his request)"
    if len(boolq_rows) < 50:
        boolq_rows = fetch_boolq_hf(200)
        boolq_source = "huggingface parquet, google/boolq validation, first 200 rows (his API unreachable)"

    gsm8k_pairs = []
    for r in gsm8k_rows:
        q = " ".join(str(r.get("question", "")).split())
        vf, ab = parse_gsm8k_answer(str(r.get("answer", "")))
        if len(q) >= 12 and ab:
            gsm8k_pairs.append((q, vf, ab))
    boolq_pairs = []
    for r in boolq_rows:
        q = " ".join(str(r.get("question", "")).split())
        ans = r.get("answer")
        if len(q) >= 12 and isinstance(ans, bool):
            bval = 1 if ans else 0
            boolq_pairs.append((q, bval, str(bval).encode("ascii")))
    if len(gsm8k_pairs) < 50 or len(boolq_pairs) < 50:
        sys.exit(f"[ERR] Insufficient dataset pairs: gsm8k={len(gsm8k_pairs)}, boolq={len(boolq_pairs)}")

    rng = random.Random(20261229)
    records, meta = [], []
    for idx in range(COUNT):
        bucket = idx % 20
        if bucket < 11:
            gl_inv, ans_type, kind = 1, 1, "boolq"
            q, bval, ab = boolq_pairs[idx % len(boolq_pairs)]
            ans_fixed = int(bval)
        elif bucket < 17:
            gl_inv, ans_type, kind = 0, 2, "gsm8k"
            q, ans_fixed, ab = gsm8k_pairs[idx % len(gsm8k_pairs)]
        else:
            gl_inv, ans_type, kind = -2, 2, "gsm8k_hard"
            q, ans_fixed, ab = gsm8k_pairs[(idx * 7 + rng.randrange(len(gsm8k_pairs))) % len(gsm8k_pairs)]
        raw_q = q.encode("utf-8", errors="ignore")[:MAX_TEXT_LEN]
        raw_a = ab[:MAX_ANS_LEN]
        records.append((gl_inv, ans_type, ans_fixed, raw_q, raw_a))
        meta.append({"idx": idx, "kind": kind, "ans_type": ans_type, "ans_fixed": ans_fixed,
                     "question": raw_q.decode("utf-8", errors="ignore"), "answer": raw_a.decode()})

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "cognitive_prompts_1024.bin"), "wb") as out:
        out.write(struct.pack("<4I", MAGIC_V2, COUNT, SCALE_FIXED, 0))
        for gl_inv, ans_type, ans_fixed, raw_q, raw_a in records:
            out.write(struct.pack("<bBHBBBBq", gl_inv, ans_type, len(raw_q), len(raw_a), 0, 0, 0, ans_fixed))
            out.write(raw_q)
            out.write(raw_a)
    json.dump(meta, open(os.path.join(a.out_dir, "e2e_prompts.json"), "w"), ensure_ascii=False)
    info = {"gsm8k_pairs": len(gsm8k_pairs), "boolq_pairs": len(boolq_pairs), "boolq_source": boolq_source,
            "failed_sources": FAILED}
    json.dump(info, open(os.path.join(a.out_dir, "e2e_prompts_info.json"), "w"))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
