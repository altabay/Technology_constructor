#!/usr/bin/env python3
"""Builds the same prompt bank as Vladimir's zvd-cognitive-duel.yml (cognitive_prompts_1024.bin,
same sources, filters, order and noise seed), and alongside it router_prompts.json with what his
file leaves out: which dataset each prompt came from, the correct answer, and the BoolQ passage.

Usage: router_prompts.py --out-dir DIR
"""
import argparse
import json
import os
import struct
import urllib.request

import numpy as np

GSM8K_URLS = [
    "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
]
BOOLQ_URLS = [
    "https://raw.githubusercontent.com/google-research-datasets/boolean-questions/master/dev.jsonl",
    "https://raw.githubusercontent.com/google-research-datasets/boolean-questions/master/train.jsonl",
]


def fetch(urls, text_keys, limit):
    """Same selection as fetch_jsonl_questions() in the duel workflow, but keeps the whole record."""
    items = []
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    for k in text_keys:
                        val = rec.get(k)
                        if isinstance(val, str) and len(val.strip()) >= 12:
                            items.append((" ".join(val.split()), rec))
                            break
                    if len(items) >= limit:
                        return items
        except Exception as exc:  # the duel ignores failed sources the same way
            print(f"[WARN] Prompt source failed ({url}): {exc}")
            SOURCE_FAILURES.append(url)
    return items


SOURCE_FAILURES = []
# The duel's fallbacks when a source gives nothing (same texts); answers added by us.
BOOLQ_FALLBACK = [
    ("Is water composed of hydrogen and oxygen atoms?", {"answer": True}),
    ("Does photosynthesis require light energy in plants?", {"answer": True}),
    ("Is the speed of light faster than sound in air?", {"answer": True}),
    ("Can penguins fly like other birds?", {"answer": False}),
]
GSM8K_FALLBACK = [
    ("Janet buys 3 dozen eggs at $2 each and sells half for $4 each. What is her net profit?",
     {"answer": "#### 0"}),
    ("A train travels 120 miles in 2 hours and returns at 40 mph. Compute total time and average speed.",
     {"answer": "#### 5"}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    gsm = fetch(GSM8K_URLS, ("question",), 600)
    boolq = fetch(BOOLQ_URLS, ("question", "passage"), 800)
    boolq_fallback = not boolq
    if not boolq:
        boolq = BOOLQ_FALLBACK
    if not gsm:
        gsm = GSM8K_FALLBACK
    boolq_short = [x for x in boolq if len(x[0]) <= 180] or boolq
    gsm_med = [x for x in gsm if 120 <= len(x[0]) <= 320] or gsm
    gsm_long = sorted(gsm, key=lambda x: len(x[0]), reverse=True)[:128] or gsm

    rng = np.random.default_rng(20261227)
    records, meta = [], []
    for idx in range(1024):
        bucket = idx % 20
        if bucket < 11:
            gl, (txt, rec), kind = 1, boolq_short[idx % len(boolq_short)], "boolq"
            gold = "yes" if rec.get("answer") else "no"
            extra = {"passage": rec.get("passage", "")}
        elif bucket < 17:
            gl, (txt, rec), kind = 0, gsm_med[idx % len(gsm_med)], "gsm8k_medium"
            gold, extra = rec["answer"].split("####")[-1].strip().replace(",", ""), {}
        elif bucket < 19:
            gl, (txt, rec), kind = -2, gsm_long[idx % len(gsm_long)], "gsm8k_long"
            gold, extra = rec["answer"].split("####")[-1].strip().replace(",", ""), {}
        else:
            gl, txt, kind, gold, extra = 0, rng.bytes(256).hex(), "noise", None, {}
        raw = txt.encode("utf-8", errors="ignore")[:512]
        records.append((gl, raw))
        meta.append({"bank_idx": idx, "kind": kind, "gl_inv": gl, "text": raw.decode("utf-8", errors="ignore"),
                     "gold": gold, **extra})

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "cognitive_prompts_1024.bin"), "wb") as f:
        f.write(struct.pack("<2I", 0x5A564450, 1024))
        for gl, raw in records:
            f.write(struct.pack("<bBH", gl, 0, len(raw)))
            f.write(raw)
    with open(os.path.join(a.out_dir, "router_prompts.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False)
    info = {"gsm8k": len(gsm), "boolq": len(boolq), "boolq_is_fallback_4_questions": boolq_fallback,
            "failed_sources": SOURCE_FAILURES, "records": len(records)}
    with open(os.path.join(a.out_dir, "router_prompts_info.json"), "w") as f:
        json.dump(info, f)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
