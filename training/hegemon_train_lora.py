#!/usr/bin/env python3
"""Standalone LoRA SFT + SimPO trainer (torch/transformers/peft only).

Design invariants:
- Diplomacy is strictly held out (`diplomacy_rows == 0`); any diplomacy row raises an error.
- SFT datasets are expected to include a 12-15% anti-forgetting math/logic/coding replay mix.
- SimPO uses `--simpo-sft-weight` (default 0.15) as an NLL anchor on chosen responses and
  `--max-dpo-steps` / `--simpo-stop-loss` to prevent over-optimization.
"""
from collections import deque
import argparse
import inspect
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
import peft
from peft import LoraConfig, get_peft_model

try:
    from transformers import AutoModelForImageTextToText
except Exception:  # pragma: no cover
    AutoModelForImageTextToText = None

TARGET_LEAVES = ["q_proj", "k_proj", "v_proj", "o_proj",
                 "gate_proj", "up_proj", "down_proj"]
VISION_MARKERS = ("vision", "visual", "merger", "projector")
EXCLUDED_MARKERS = VISION_MARKERS + ("lm_head", "embed")


def read_jsonl(path):
    rows = []
    if not path or not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                game_tag = str(
                    (rec.get("meta") or {}).get("game") or rec.get("game") or ""
                ).lower()
                if game_tag == "diplomacy":
                    raise ValueError(
                        f"Held-out violation: found diplomacy row in {path}; Diplomacy must stay 100% held out."
                    )
                rows.append(rec)
    return rows


def apply_template(tokenizer, messages, add_gen):
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_gen,
            enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_gen)


def encode_sft(tokenizer, messages, max_len):
    prompt_text = apply_template(tokenizer, messages[:-1], True)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    resp_text = messages[-1]["content"] + (tokenizer.eos_token or "")
    resp_ids = tokenizer(resp_text, add_special_tokens=False)["input_ids"]
    if len(resp_ids) > max_len:
        resp_ids = resp_ids[:max_len]
    budget = max_len - len(resp_ids)
    if budget < 0:
        budget = 0
    if len(prompt_ids) > budget:
        prompt_ids = prompt_ids[len(prompt_ids) - budget:] if budget > 0 else []
    input_ids = prompt_ids + resp_ids
    labels = [-100] * len(prompt_ids) + list(resp_ids)
    return input_ids, labels


class SFTDataset(Dataset):
    def __init__(self, rows, tokenizer, max_len):
        self.items = []
        for r in rows:
            msgs = r.get("messages") or r.get("conversations")
            if not msgs:
                continue
            ids, labels = encode_sft(tokenizer, msgs, max_len)
            if len(ids) == 0:
                continue
            self.items.append((ids, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, pad_id):
    maxlen = max(len(x[0]) for x in batch)
    input_ids, labels, attn = [], [], []
    for ids, lab in batch:
        pad = maxlen - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(lab + [-100] * pad)
        attn.append([1] * len(ids) + [0] * pad)
    return (torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(attn, dtype=torch.long))


def find_targets(model, target_leaves=None):
    allowed = set(target_leaves if target_leaves is not None else TARGET_LEAVES)
    targets = set()
    matched_full = []
    excluded_full = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        leaf = name.split(".")[-1]
        if leaf not in allowed:
            continue
        low = name.lower()
        if any(m in low for m in EXCLUDED_MARKERS):
            excluded_full.append(name)
            continue
        targets.add(leaf)
        matched_full.append(name)
    return sorted(targets), sorted(matched_full), sorted(excluded_full)


def _read_model_meta(model_id_or_path):
    cfg_path = os.path.join(model_id_or_path, "config.json")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get("architectures") or [], str(data.get("model_type") or "")
        except Exception:
            pass
    try:
        cfg = AutoConfig.from_pretrained(model_id_or_path, trust_remote_code=True)
        return getattr(cfg, "architectures", None) or [], str(getattr(cfg, "model_type", "") or "")
    except Exception:
        return [], ""


def load_model(args):
    archs, model_type = _read_model_meta(args.model)
    use_vlm = any(str(a).endswith("ForConditionalGeneration") for a in archs)
    if use_vlm:
        if AutoModelForImageTextToText is None:
            raise RuntimeError(
                f"Architecture {archs} requires transformers.AutoModelForImageTextToText"
            )
        loader_cls = AutoModelForImageTextToText
    else:
        loader_cls = AutoModelForCausalLM

    prefer_eager = ("inkling2" in model_type.lower() or
                    any("Inkling2" in str(a) for a in archs))
    attn_impl = "eager" if prefer_eager else "sdpa"
    kwargs = dict(torch_dtype=torch.bfloat16, device_map="auto",
                  trust_remote_code=True, attn_implementation=attn_impl)
    try:
        return loader_cls.from_pretrained(args.model, **kwargs)
    except ValueError as exc:
        if attn_impl == "sdpa" and (
            "scaled_dot_product_attention" in str(exc) or "does not support" in str(exc)
        ):
            kwargs["attn_implementation"] = "eager"
            return loader_cls.from_pretrained(args.model, **kwargs)
        raise


def evaluate(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for input_ids, labels, attn in loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attn = attn.to(device)
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            total += float(out.loss.item())
            count += 1
    model.train()
    return total / max(count, 1)


def train_sft(model, loader, args, device):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    epoch_steps = max(1, math.ceil(len(loader) * args.epochs / args.grad_accum))
    total_steps = min(epoch_steps, args.max_steps) if args.max_steps > 0 else epoch_steps
    warmup = max(1, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    model.train()
    step = 0
    opt_step = 0
    last_loss = 0.0
    reached_max = False
    for epoch in range(int(math.ceil(args.epochs))):
        for input_ids, labels, attn in loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attn = attn.to(device)
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            loss = out.loss / args.grad_accum
            loss.backward()
            last_loss = float(out.loss.item())
            step += 1
            if step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                opt_step += 1
                if opt_step % 10 == 0:
                    print(f"[sft] opt_step={opt_step} loss={last_loss:.4f} "
                          f"lr={sched.get_last_lr()[0]:.2e}", flush=True)
                if args.max_steps > 0 and opt_step >= args.max_steps:
                    reached_max = True
                    break
        if reached_max:
            break
    if step % args.grad_accum != 0 and not reached_max:
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        opt_step += 1
    return opt_step, last_loss


def seq_logprob(model, input_ids, labels, device):
    input_ids = input_ids.to(device)
    labels = labels.to(device)
    out = model(input_ids=input_ids)
    logits = out.logits[:, :-1, :]
    tgt = input_ids[:, 1:]
    mask = labels[:, 1:] != -100
    logp = F.log_softmax(logits.float(), dim=-1)
    gathered = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    gathered = gathered * mask
    denom = mask.sum(dim=1).clamp(min=1)
    return gathered.sum(dim=1) / denom


def build_pair(tokenizer, prompt, resp, max_len):
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    r_ids = tokenizer(resp + (tokenizer.eos_token or ""),
                      add_special_tokens=False)["input_ids"]
    if len(r_ids) > max_len:
        r_ids = r_ids[:max_len]
    budget = max_len - len(r_ids)
    if len(p_ids) > budget:
        p_ids = p_ids[len(p_ids) - budget:] if budget > 0 else []
    ids = p_ids + r_ids
    labels = [-100] * len(p_ids) + list(r_ids)
    return ids, labels


def train_dpo(model, rows, tokenizer, args, device):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.dpo_lr)
    model.train()
    steps = 0
    max_dpo_steps = int(getattr(args, "max_dpo_steps", 0) or 0)
    stop_loss = float(getattr(args, "simpo_stop_loss", 0.02))
    sft_weight = float(getattr(args, "simpo_sft_weight", 0.15))
    recent_losses = deque(maxlen=5)
    for epoch in range(int(math.ceil(args.dpo_epochs))):
        for r in rows:
            prompt = r.get("prompt") or ""
            chosen = r.get("chosen") or ""
            rejected = r.get("rejected") or ""
            if not chosen or not rejected:
                continue
            c_ids, c_lab = build_pair(tokenizer, prompt, chosen, args.max_seq_len)
            r_ids, r_lab = build_pair(tokenizer, prompt, rejected, args.max_seq_len)
            lp_c = seq_logprob(model, torch.tensor([c_ids]), torch.tensor([c_lab]), device)
            lp_r = seq_logprob(model, torch.tensor([r_ids]), torch.tensor([r_lab]), device)
            margin = args.dpo_beta * (lp_c - lp_r) - args.dpo_gamma
            loss = -F.logsigmoid(margin).mean() + sft_weight * (-lp_c).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
            steps += 1
            loss_val = float(loss.item())
            recent_losses.append(loss_val)
            if steps % 10 == 0:
                print(f"[simpo] step={steps} loss={loss_val:.4f}", flush=True)
            if stop_loss > 0.0 and len(recent_losses) >= 5:
                avg_loss = sum(recent_losses) / len(recent_losses)
                if avg_loss < stop_loss:
                    print(
                        f"[simpo] early-stop at step={steps} avg5_loss={avg_loss:.4f}",
                        flush=True,
                    )
                    return steps
            if max_dpo_steps > 0 and steps >= max_dpo_steps:
                print(
                    f"[simpo] reached max_dpo_steps={max_dpo_steps} at step={steps}",
                    flush=True,
                )
                return steps
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sft-data", required=True)
    ap.add_argument("--eval-data", default=None)
    ap.add_argument("--dpo-data", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--dpo-epochs", type=float, default=1.0)
    ap.add_argument("--dpo-lr", type=float, default=3e-5)
    ap.add_argument("--dpo-beta", type=float, default=2.0)
    ap.add_argument("--dpo-gamma", type=float, default=0.5)
    ap.add_argument("--max-dpo-steps", type=int, default=0)
    ap.add_argument("--simpo-stop-loss", type=float, default=0.02)
    ap.add_argument("--simpo-sft-weight", type=float, default=0.15)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--target-modules", default=None)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-seq-len", type=int, default=3072)
    ap.add_argument("--merge-out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_model(args)
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.config.use_cache = False
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.use_cache = False

    target_leaves = None
    if args.target_modules is not None:
        target_leaves = [s.strip() for s in args.target_modules.split(",") if s.strip()]
        if not target_leaves:
            print("ERROR: --target-modules resolved to empty list", file=sys.stderr)
            sys.exit(1)

    targets, matched_full, excluded_full = find_targets(model, target_leaves)
    if not targets:
        print("ERROR: no LoRA target modules found", file=sys.stderr)
        sys.exit(1)

    lora_kwargs = dict(r=args.lora_r, lora_alpha=args.lora_alpha,
                       lora_dropout=0.05, bias="none",
                       task_type="CAUSAL_LM", target_modules=targets,
                       exclude_modules=r".*(vision|visual|merger|projector|audio|embed|lm_head).*")
    lora_cfg = LoraConfig(**lora_kwargs)
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id

    sft_rows = read_jsonl(args.sft_data)
    sft_ds = SFTDataset(sft_rows, tokenizer, args.max_seq_len)
    sft_loader = DataLoader(sft_ds, batch_size=1, shuffle=True,
                            collate_fn=lambda b: collate(b, pad_id))

    eval_loader = None
    init_eval = None
    if args.eval_data:
        eval_rows = read_jsonl(args.eval_data)
        eval_ds = SFTDataset(eval_rows, tokenizer, args.max_seq_len)
        if len(eval_ds) > 0:
            eval_loader = DataLoader(eval_ds, batch_size=1, shuffle=False,
                                     collate_fn=lambda b: collate(b, pad_id))
            init_eval = evaluate(model, eval_loader, device)
            print(f"[eval] init_loss={init_eval:.4f}", flush=True)

    sft_steps, final_train_loss = train_sft(model, sft_loader, args, device)

    final_eval = None
    if eval_loader is not None:
        final_eval = evaluate(model, eval_loader, device)
        print(f"[eval] final_loss={final_eval:.4f}", flush=True)

    dpo_steps = 0
    dpo_rows = read_jsonl(args.dpo_data) if args.dpo_data else []
    if dpo_rows:
        dpo_steps = train_dpo(model, dpo_rows, tokenizer, args, device)

    os.makedirs(args.out_dir, exist_ok=True)
    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    receipt = {
        "model": args.model,
        "targets": targets,
        "trainable_params": trainable,
        "total_params": total,
        "init_eval_loss": init_eval,
        "final_eval_loss": final_eval,
        "final_train_loss": final_train_loss,
        "sft_steps": sft_steps,
        "dpo_steps": dpo_steps,
        "wall_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(args.out_dir, "train_receipt.json"), "w",
              encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)

    if args.merge_out:
        merged = model.merge_and_unload()
        os.makedirs(args.merge_out, exist_ok=True)
        merged.save_pretrained(args.merge_out)
        tokenizer.save_pretrained(args.merge_out)

    print(json.dumps(receipt, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
