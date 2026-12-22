#!/usr/bin/env python3
"""E9 held-out eval with Hugging Face generate: same tasks and exact-match scoring as `lfqlm-bench eval`.

  python3 scripts/e9_eval.py --out-dir results --adapter <dir>                    # T4: three conditions
  python3 scripts/e9_eval.py --tiny --limit 6 --out-dir .work/e9/tiny-eval         # CPU plumbing test

Conditions (one result file each, skipped if it exists, so a disconnect loses at most one condition):
  base-fewshot   base model, the prompt lfqlm-bench sends (system prompt + 6 examples)
  base-zeroshot  base model, system prompt only
  tuned          base model + LoRA adapter, no system prompt (the short prompt)
Greedy decoding, max 48 new tokens. Prompt tokens are counted with the same chat template that generates.
The base is loaded 4-bit NF4 with fp16 compute, so numbers differ from the GGUF Q4_K_M runs of lfqlm-bench.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e9_common as C

ROOT = Path(__file__).resolve().parent.parent
BASE = "Qwen/Qwen3-4B-Instruct-2507"
CONDITIONS = [("base-fewshot", "fewshot", False), ("base-zeroshot", "zeroshot", False), ("tuned", "tuned", True)]


def run_condition(model, tok, rows, mode, bs, max_new):
    import torch
    tok.padding_side = "left"
    texts = [tok.apply_chat_template(C.build_messages(mode, r["page"], r["task"]), tokenize=False,
                                     add_generation_prompt=True) for r in rows]
    # longest first keeps padding small and surfaces out-of-memory early
    order = sorted(range(len(rows)), key=lambda i: -len(texts[i]))
    outs, ptoks = [None] * len(rows), [0] * len(rows)
    t0 = time.time()
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for j, i in enumerate(idx):
            outs[i] = tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            ptoks[i] = int(enc["attention_mask"][j].sum())
    secs = time.time() - t0
    res, verbs = [], defaultdict(lambda: [0, 0])
    for r, o, p in zip(rows, outs, ptoks):
        valid, exact = C.score(o, r["expected"])
        v = r["expected"].split()[0]
        verbs[v][0] += exact
        verbs[v][1] += 1
        res.append({"task": r["task"], "expected": r["expected"], "output": o, "valid": valid, "exact": exact,
                    "prompt_tokens": p})
    n = len(rows)
    return {"mode": mode, "tasks": n, "valid_rate": sum(x["valid"] for x in res) / n,
            "exact_rate": sum(x["exact"] for x in res) / n,
            "mean_prompt_tokens": sum(ptoks) / n, "seconds": round(secs, 1), "by_verb": dict(verbs), "results": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--adapter", help="LoRA adapter dir (needed for the tuned condition)")
    ap.add_argument("--eval-file", default=str(ROOT / "eval" / "actions-large.jsonl"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="exp-e9-1")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--only", help="comma list of conditions")
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = C.load_jsonl(a.eval_file)[:a.limit]
    want = set(a.only.split(",")) if a.only else {c[0] for c in CONDITIONS}
    todo = [c for c in CONDITIONS if c[0] in want and not (out / f"{a.prefix}-{c[0]}.json").exists()]
    if not todo:
        print("all requested conditions already have result files")
        return
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if a.tiny:
        from transformers import Qwen3Config
        cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048)
        model = AutoModelForCausalLM.from_config(cfg)
    else:
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(a.base, quantization_config=q, dtype=torch.float16,
                                                     device_map={"": 0}, attn_implementation="sdpa")
    model.eval()
    peft_loaded = False
    for name, mode, needs_adapter in todo:  # base conditions come first in CONDITIONS
        m = model
        if needs_adapter:
            if not a.adapter:
                print(f"skip {name}: --adapter not given")
                continue
            from peft import PeftModel
            if not peft_loaded:
                model = PeftModel.from_pretrained(model, a.adapter)
                model.eval()
                peft_loaded = True
            m = model
        res = run_condition(m, tok, rows, mode, a.batch_size, a.max_new_tokens)
        res.update({"condition": name, "base": a.base, "adapter": a.adapter if needs_adapter else None,
                    "eval_file": a.eval_file, "tiny_random_model": a.tiny,
                    "peak_gpu_mem_mib": round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None})
        (out / f"{a.prefix}-{name}.json").write_text(json.dumps(res, indent=1))
        print(f"{name}: exact {res['exact_rate']:.3f} valid {res['valid_rate']:.3f} "
              f"prompt tokens {res['mean_prompt_tokens']:.1f} in {res['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
