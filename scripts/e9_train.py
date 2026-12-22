#!/usr/bin/env python3
"""E9: QLoRA fine-tune of Qwen3-4B-Instruct-2507 to answer in the line action format with a short prompt.

  python3 scripts/e9_train.py --out-dir /content/drive/MyDrive/lfqlm-e9/adapter      # T4, real run
  python3 scripts/e9_train.py --tiny --max-steps 3 --out-dir .work/e9/tiny-adapter   # CPU plumbing test

Design (T4: 15 GB, compute capability 7.5): 4-bit NF4 base (bitsandbytes), fp16 compute and fp16 autocast
(no bf16 on a T4), LoRA r=16 on all attention and MLP projections, gradient checkpointing, SDPA attention
(no FlashAttention-2 on a T4). Loss only on the answer tokens. Checkpoints go to --out-dir every
--save-steps and the run resumes from the newest one, so a Colab disconnect costs at most that many steps.
The adapter (tens of MB) is saved to --out-dir/final; base weights are never saved.
`--tiny` builds a random 2-layer Qwen3 on CPU (tokenizer is the real one) to test data, masking and the
Trainer loop only. It says nothing about quality or GPU memory.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e9_common as C

BASE = "Qwen/Qwen3-4B-Instruct-2507"
ROOT = Path(__file__).resolve().parent.parent


def encode_example(tok, row, max_len):
    """Prompt tokens are masked (-100); answer tokens plus <|im_end|> are the target."""
    prompt = tok.apply_chat_template(C.build_messages("tuned", row["page"], row["task"]),
                                     tokenize=False, add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(row["expected"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    ids = (p + a)[:max_len]
    labels = ([-100] * len(p) + a)[:max_len]
    return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}


class Collate:
    def __init__(self, pad_id):
        self.pad = pad_id

    def __call__(self, batch):
        import torch
        n = max(len(b["input_ids"]) for b in batch)
        out = {"input_ids": [], "labels": [], "attention_mask": []}
        for b in batch:
            k = n - len(b["input_ids"])
            out["input_ids"].append(b["input_ids"] + [self.pad] * k)
            out["labels"].append(b["labels"] + [-100] * k)
            out["attention_mask"].append(b["attention_mask"] + [0] * k)
        return {k: torch.tensor(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--data-dir", default=str(ROOT / ".work" / "e9"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--tiny", action="store_true", help="CPU plumbing test with a random tiny model")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model

    set_seed(9001)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train = C.load_jsonl(Path(a.data_dir) / "train.jsonl")
    val = C.load_jsonl(Path(a.data_dir) / "val.jsonl")
    if a.tiny:
        train, val = train[:48], val[:16]
    tr = [encode_example(tok, r, a.max_len) for r in train]
    va = [encode_example(tok, r, a.max_len) for r in val]
    print(f"train {len(tr)} val {len(va)} max tokens {max(len(x['input_ids']) for x in tr)} "
          f"mean tokens {sum(len(x['input_ids']) for x in tr) / len(tr):.1f}", flush=True)

    if a.tiny:
        from transformers import Qwen3Config
        cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512)
        model = AutoModelForCausalLM.from_config(cfg)
        fp16 = False
    else:
        assert torch.cuda.is_available(), "no GPU: use Runtime > Change runtime type > GPU"
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(a.base, quantization_config=q, dtype=torch.float16,
                                                     device_map={"": 0}, attn_implementation="sdpa")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        fp16 = True
    lcfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=str(out / "ckpt"), per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=a.batch_size, gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=5, logging_steps=5, save_steps=a.save_steps, save_total_limit=2,
        eval_strategy="steps", eval_steps=a.save_steps if not a.tiny else 2, fp16=fp16, bf16=False,
        optim="adamw_torch" if a.tiny else "paged_adamw_8bit", report_to="none", remove_unused_columns=False,
        activation_checkpointing=not a.tiny, activation_checkpointing_kwargs={"use_reentrant": False},
        use_cpu=a.tiny, seed=9001)
    trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=va, data_collator=Collate(tok.pad_token_id))

    ckpts = sorted((out / "ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    t0 = time.time()
    trainer.train(resume_from_checkpoint=str(ckpts[-1]) if ckpts else None)
    secs = time.time() - t0
    model.save_pretrained(out / "final")
    tok.save_pretrained(out / "final")
    info = {"base": a.base, "tiny": a.tiny, "train_rows": len(tr), "val_rows": len(va), "epochs": a.epochs,
            "resumed_from": ckpts[-1].name if ckpts else None, "train_seconds_this_session": round(secs, 1),
            "log_history": trainer.state.log_history,
            "peak_gpu_mem_mib": round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None}
    (out / "train_info.json").write_text(json.dumps(info, indent=1))
    print("saved adapter to", out / "final", "in", round(secs), "s")


if __name__ == "__main__":
    main()
