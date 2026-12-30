#!/usr/bin/env python3
"""Second half of the e2e track.

1. Reads the log of Vladimir's unchanged 13.12_zvd_e2e_inference.cpp (run with --show-samples so
   that it prints every answer) and takes ZVD's answer for every prompt plus his own metrics.
2. Lets the official Microsoft bitnet.cpp (llama-completion, same GGUF, same threads, same cores)
   answer the same prompts the same way the duel does: the raw question with BOS, greedy, 32 tokens.
3. Grades both with an exact Python port of the duel's grader and compares the answers.

Usage: e2e_eval.py --prompts e2e_prompts.json --duel-log duel_e2e_stdout.log --completion llama-completion
                   --model ggml-model-i2_s.gguf --threads 2 [--cores 0,1] --out e2e_answers.jsonl
"""
import argparse
import json
import math
import os
import re
import subprocess


def parse_last_number_fixed(text):
    """Port of parse_last_number_fixed() in the duel."""
    end = len(text)
    while end > 0 and not text[end - 1].isdigit():
        end -= 1
    if end == 0:
        return None
    start = end
    while start > 0 and (text[start - 1].isdigit() or text[start - 1] in ".,"):
        start -= 1
    if start > 0 and text[start - 1] in "-+":
        start -= 1
    clean = text[start:end].replace(",", "")
    m = re.match(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", clean)
    if not m:
        return None
    try:
        val = float(m.group(0))
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return int(round(val * 10000.0))


def parse_boolq_answer(text):
    """Port of parse_boolq_answer() in the duel."""
    words = re.findall(r"[A-Za-z]+", text)
    words = [w.lower() for w in words]
    for i, w in enumerate(words):
        if w == "not" and i + 1 < len(words):
            if words[i + 1] in ("true", "yes"):
                return 0
            if words[i + 1] in ("false", "no"):
                return 1
        if w in ("yes", "true"):
            return 1
        if w in ("no", "false"):
            return 0
    return -1


def grade(rec, text):
    if rec["ans_type"] == 2:
        p = parse_last_number_fixed(text)
        return p is not None and abs(p - rec["ans_fixed"]) <= 1
    if rec["ans_type"] == 1:
        return parse_boolq_answer(text) == (1 if rec["ans_fixed"] != 0 else 0)
    return None


def first_words(t, n=3):
    return " ".join(re.findall(r"\w+", t.lower())[:n])


def parse_duel_log(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    answers = {}
    for m in re.finditer(r"\[SAMPLE (\d+)\] Q: .*? \| EXPECTED: .*? \| AGENT_ANSWER: (.*?)(?=\n\[SAMPLE \d+\] Q: |\n\[PREFILL\])",
                         text, re.S):
        answers[int(m.group(1))] = m.group(2)
    metrics = {}
    pats = {
        "ms_prefill_tok_s": r"\[PREFILL\] ms_tok_s=([0-9.]+)", "zvd_prefill_tok_s": r"\[PREFILL\].*zvd_tok_s=([0-9.]+)",
        "ms_decode_tok_s": r"\[DECODE\]\s+ms_tok_s=([0-9.]+)", "zvd_decode_tok_s": r"\[DECODE\].*zvd_tok_s=([0-9.]+)",
        "logits_cosine": r"LOGITS_MIN_COSINE=([-0-9.naninf]+)", "logits_finite": r"ALL_LOGITS_FINITE=(\d+)",
        "pass_at_1": r"PASS_AT_1_PCT=([0-9.]+)", "passed": r"ALL_ZVD_E2E_DUEL_PASSED=(\d+)",
        "kirchhoff": r"KIRCHHOFF_INVARIANT=(\d+/\d+)", "mean_vac": r"mean_vac=([0-9.]+)%",
        "arbiter_ns": r"\[ARBITER\] ns_per_req=([0-9.]+)",
    }
    for k, p in pats.items():
        m = re.search(p, text)
        metrics[k] = m.group(1) if m else None
    q = re.search(r"\[QUALITY\] gsm8k=([0-9.]+)% \((\d+)/(\d+)\) boolq=([0-9.]+)% \((\d+)/(\d+)\)", text)
    if q:
        metrics["gsm8k"] = f"{q.group(2)}/{q.group(3)}"
        metrics["boolq"] = f"{q.group(5)}/{q.group(6)}"
    metrics["chunk_decode_tokens"] = [int(x) for x in re.findall(r"active_dec_toks=(\d+)", text)]
    return answers, metrics


def ms_answer(a, question):
    cmd = [a.completion, "-m", a.model, "-p", question, "-n", "32", "-t", str(a.threads), "--temp", "0",
           "-no-cnv", "--no-display-prompt", "-c", "1024", "--seed", "1"]
    if a.cores:
        cmd = ["taskset", "-c", a.cores] + cmd
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
    return r.stdout.replace("[end of text]", "").rstrip("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--duel-log", required=True)
    ap.add_argument("--completion", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--cores", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics-out", required=True)
    ap.add_argument("--ms-cache", default="", help="JSON file to reuse/save Microsoft's answers")
    ap.add_argument("--ref", default="", help="hf_answers.json from e2e_hfref.py (transformers reference)")
    a = ap.parse_args()
    recs = json.load(open(a.prompts))
    zvd, metrics = parse_duel_log(a.duel_log)
    json.dump(metrics, open(a.metrics_out, "w"), indent=1)
    n = len(zvd)
    print(f"[e2e_eval] {n} ZVD answers in the duel log")
    cache = {}
    if a.ms_cache and os.path.exists(a.ms_cache):
        cache = {int(k): v for k, v in json.load(open(a.ms_cache)).items()}
    ref = {}
    if a.ref and os.path.exists(a.ref):
        ref = {int(k): v for k, v in json.load(open(a.ref)).items()}
    with open(a.out, "w") as f:
        for i in range(n):
            rec = recs[i]
            if i not in cache:
                cache[i] = ms_answer(a, rec["question"])
            ms = cache[i]
            z = zvd.get(i, "")
            out = {"idx": i, "kind": rec["kind"], "question": rec["question"], "expected": rec["answer"],
                   "zvd": z, "ms": ms, "zvd_correct": grade(rec, z), "ms_correct": grade(rec, ms),
                   "same_text": z.strip() == ms.strip(),
                   "zvd_is_prefix_of_ms": bool(z.strip()) and ms.strip().startswith(z.strip())}
            if i in ref:
                hf = ref[i]
                out.update({"hf": hf, "hf_correct": grade(rec, hf),
                            "zvd_same_as_hf": z.strip() == hf.strip(), "ms_same_as_hf": ms.strip() == hf.strip(),
                            "zvd_first_word_as_hf": first_words(z) == first_words(hf),
                            "ms_first_word_as_hf": first_words(ms) == first_words(hf)})
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            if i % 16 == 0:
                print(f"[e2e_eval] {i + 1}/{n}", flush=True)
    if a.ms_cache:
        json.dump(cache, open(a.ms_cache, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
