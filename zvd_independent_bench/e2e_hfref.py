#!/usr/bin/env python3
"""Reference answers for the e2e track from Microsoft's own model in Hugging Face transformers
(microsoft/bitnet-b1.58-2B-4T, the implementation Microsoft publishes with the weights), answering
the same prompts the same way the duel does: raw question with BOS, greedy, up to 32 new tokens.

Why: Microsoft's GGUF on the current bitnet.cpp answers raw prompts with repetitive loops, so it is
not a trustworthy reference for "correct output" on its own.

Usage: e2e_hfref.py --prompts e2e_prompts.json --n 128 --model-dir DIR --out hf_answers.json
"""
import argparse
import json
import os
import time

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "generation_config.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for f in FILES:
        if not os.path.exists(os.path.join(a.model_dir, f)):
            hf_hub_download("microsoft/bitnet-b1.58-2B-4T", f, local_dir=a.model_dir)
    torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, torch_dtype=torch.bfloat16)
    model.eval()
    recs = json.load(open(a.prompts))[: a.n]
    out = {}
    t0 = time.time()
    for i, r in enumerate(recs):
        enc = tok(r["question"], return_tensors="pt")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
        out[i] = tok.decode(g[0][enc.input_ids.shape[1]:], skip_special_tokens=True)
        if i % 16 == 0:
            print(f"[hfref] {i + 1}/{len(recs)} {time.time() - t0:.0f}s", flush=True)
    json.dump(out, open(a.out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
