#!/usr/bin/env python3
"""Builds the same prompt bank as Vladimir's zvd-cognitive-duel.yml (version of 30 Dec 2026, the
"honest ZVDP prompt bank"): 512 BoolQ questions (google/boolq validation via Hugging Face
datasets-server) + 512 GSM8K questions (openai/grade-school-math test), shuffled with
numpy default_rng(20261230), gl_inv = 0 for every record. Alongside it writes router_prompts.json
with what his file leaves out: the dataset of each prompt and its correct answer.

Usage: router_prompts.py --out-dir DIR
"""
import argparse
import io
import json
import os
import struct
import sys
import urllib.request

import numpy as np

GSM8K_URLS = [
    "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
]
FAILED = []


def fetch_gsm8k(limit=700):
    """Same selection as fetch_jsonl_questions(gsm8k_urls, ("question",), limit=700) in his workflow."""
    items = []
    for url in GSM8K_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    q = rec.get("question")
                    if isinstance(q, str) and len(q.strip()) >= 12:
                        gold = str(rec.get("answer", "")).split("####")[-1].strip().replace(",", "")
                        items.append((" ".join(q.split()), gold))
                    if len(items) >= limit:
                        return items
        except Exception as exc:
            print(f"[WARN] Prompt source failed ({url}): {exc}", file=sys.stderr)
            FAILED.append(url)
    return items


def fetch_boolq_api(limit=700):
    """Same requests as fetch_boolq_hf_questions(limit=700) in his workflow (pages at offsets 0..500)."""
    items = []
    for offset in (0, 100, 200, 300, 400, 500):
        length = min(100, max(0, limit - len(items)))
        if length <= 0:
            break
        url = ("https://datasets-server.huggingface.co/rows"
               f"?dataset=google%2Fboolq&config=default&split=validation&offset={offset}&length={length}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
            for entry in payload.get("rows", []):
                row = entry.get("row", {}) if isinstance(entry, dict) else {}
                q = row.get("question") if isinstance(row, dict) else None
                if isinstance(q, str) and len(q.strip()) >= 12:
                    items.append((" ".join(q.split()), "yes" if row.get("answer") else "no",
                                  row.get("passage", "")))
                    if len(items) >= limit:
                        return items
        except Exception as exc:
            print(f"[WARN] BoolQ HF API failed (offset={offset}): {exc}", file=sys.stderr)
            FAILED.append(url)
    return items


def fetch_boolq_parquet(limit=600):
    """Fallback when datasets-server is unreachable: the same rows from the split's parquet file."""
    import pyarrow.parquet as pq
    url = "https://huggingface.co/datasets/google/boolq/resolve/main/data/validation-00000-of-00001.parquet"
    data = urllib.request.urlopen(url, timeout=60).read()
    items = []
    for row in pq.read_table(io.BytesIO(data)).to_pylist()[:limit]:
        q = row.get("question")
        if isinstance(q, str) and len(q.strip()) >= 12:
            items.append((" ".join(q.split()), "yes" if row.get("answer") else "no", row.get("passage", "")))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    gsm = fetch_gsm8k(700)
    boolq = fetch_boolq_api(700)
    source = "huggingface datasets-server (his request)"
    if len(boolq) < 512:
        boolq = fetch_boolq_parquet(600)
        source = "huggingface parquet, same rows (datasets-server unreachable)"
    if len(boolq) < 512 or len(gsm) < 512:
        sys.exit(f"[ERR] Insufficient real questions: boolq={len(boolq)}, gsm8k={len(gsm)}")

    pool = [(q, "boolq", gold, passage) for q, gold, passage in boolq[:512]] + \
           [(q, "gsm8k", gold, "") for q, gold in gsm[:512]]
    perm = np.random.default_rng(20261230).permutation(len(pool))
    os.makedirs(a.out_dir, exist_ok=True)
    meta = []
    with open(os.path.join(a.out_dir, "cognitive_prompts_1024.bin"), "wb") as f:
        f.write(struct.pack("<2I", 0x5A564450, 1024))
        for i, idx in enumerate(perm):
            txt, kind, gold, passage = pool[int(idx)]
            raw = txt.encode("utf-8", errors="ignore")[:512]
            f.write(struct.pack("<bBH", 0, 0, len(raw)))
            f.write(raw)
            meta.append({"bank_idx": i, "kind": kind, "gl_inv": 0, "text": raw.decode("utf-8", errors="ignore"),
                         "gold": gold, "passage": passage})
    json.dump(meta, open(os.path.join(a.out_dir, "router_prompts.json"), "w"), ensure_ascii=False)
    info = {"gsm8k": len(gsm), "boolq": len(boolq), "boolq_source": source, "boolq_is_fallback_4_questions": False,
            "failed_sources": FAILED, "records": 1024, "bank_version": "honest-v1 (30 Dec)"}
    json.dump(info, open(os.path.join(a.out_dir, "router_prompts_info.json"), "w"))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
