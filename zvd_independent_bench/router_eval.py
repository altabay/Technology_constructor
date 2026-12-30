#!/usr/bin/env python3
"""Checks what the "cognitive theatre" step budgets do to the answers.

For each of the duel's requests (the first REQUESTS of cognitive_prompts_1024.bin) a real
language model answers the prompt three times, with greedy decoding:
  ms128     - 128 generated tokens, what the Microsoft side of the duel runs for every request
  zvd_chunk - the number of steps the duel actually runs for the request's 64-agent chunk
  zvd_agent - the request's own budget from the arbiter (0 = vetoed: no answer at all)
and the answers are scored against the datasets' correct answers.

Usage: router_eval.py --prompts router_prompts.json --budgets budgets_as_is.tsv
                      --completion llama-completion --model model.gguf --threads 4 --out answers.jsonl
"""
import argparse
import csv
import json
import re
import subprocess

SYSTEM = {
    "gsm8k": "Solve the problem. Be brief, at most 3 short lines of working. End with: Answer: <number>",
    "boolq": "Answer the question with yes or no, then one short sentence.",
}


def chatml(system, user):
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def generate(a, prompt, n, cache):
    if n <= 0:
        return ""
    key = (prompt, n)
    if key not in cache:
        cmd = [a.completion, "-m", a.model, "-p", prompt, "-n", str(n), "-t", str(a.threads), "--temp", "0",
               "-no-cnv", "--no-display-prompt", "-c", "2048", "--seed", "1"]
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
        cache[key] = r.stdout.replace("[end of text]", "").strip()
    return cache[key]


def num(s):
    try:
        v = float(s.replace(",", "").rstrip("."))
        return v
    except ValueError:
        return None


def score(kind, out, gold):
    if gold is None:
        return None
    if kind.startswith("gsm8k"):
        m = re.findall(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", out)
        cand = m[-1] if m else (re.findall(r"-?[\d,]*\.?\d+", out) or [None])[-1]
        if cand is None:
            return False
        v, g = num(cand), num(gold)
        return v is not None and g is not None and abs(v - g) < 1e-6
    m = re.search(r"\b(yes|no)\b", out.lower())
    return bool(m) and m.group(1) == gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--budgets", required=True)
    ap.add_argument("--completion", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--baseline", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N requests (0 = all)")
    ap.add_argument("--boolq-passage", action="store_true",
                    help="give the model the BoolQ passage too (the duel's bank holds the question only)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = json.load(open(a.prompts))
    rows = list(csv.DictReader(open(a.budgets), delimiter="\t"))
    if a.limit:
        rows = rows[: a.limit]
    cache = {}
    with open(a.out, "w") as f:
        for i, r in enumerate(rows):
            m = meta[int(r["bank_idx"])]
            kind = m["kind"]
            rec = {"req_id": int(r["req_id"]), "kind": kind, "gold": m["gold"], "directive": r["directive"],
                   "agent_budget": int(r["agent_budget"]), "chunk_steps": int(r["chunk_steps"])}
            if kind != "noise":
                if kind == "boolq":
                    user = ((m.get("passage", "") + "\n\n") if (a.boolq_passage and m.get("passage")) else "") + m["text"]
                    prompt = chatml(SYSTEM["boolq"], user)
                else:
                    prompt = chatml(SYSTEM["gsm8k"], m["text"])
                for name, n in (("ms128", a.baseline), ("zvd_chunk", rec["chunk_steps"]),
                                ("zvd_agent", rec["agent_budget"])):
                    out = generate(a, prompt, n, cache)
                    rec[name] = {"tokens": n, "correct": score(kind, out, m["gold"]), "answer": out[-300:]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"[router_eval] {i + 1}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
