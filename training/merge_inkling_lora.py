#!/usr/bin/env python3
"""Merge PEFT LoRA weights for Inkling2LoopForConditionalGeneration back into raw Inkling-2-Mini safetensors."""
import argparse
import json
import math
import os
import re
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

BASE_SAFETENSORS_NAME = "model-00001-of-00001.safetensors"

ATTN_MAP = {
    "self_attn.q_proj.linear": "attn.wq_du.weight",
    "self_attn.k_proj.linear": "attn.wk_dv.weight",
    "self_attn.v_proj.linear": "attn.wv_dv.weight",
    "self_attn.o_proj.linear": "attn.wo_ud.weight",
    "self_attn.o_proj.gate_proj": "attn.gate_attn.weight",
    "self_attn.relative_position_bias.linear": "attn.wr_du.weight",
}

LORA_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:model\.language_model\.)?layers\.(\d+)\."
    r"(self_attn\.[^.]+(?:\.[^.]+)?)\.(lora_[AB])(?:\.[^.]+)?\.weight$"
)


def parse_lora_pairs(lora_tensors):
    """Group PEFT LoRA A/B weights by (layer_idx, self_attn_subpath) and validate every key."""
    pairs = {}
    for key, tensor in lora_tensors.items():
        m = LORA_KEY_RE.match(key)
        if not m:
            raise ValueError(f"Unrecognized LoRA key in adapter_model.safetensors: {key}")
        layer_idx = int(m.group(1))
        subpath = m.group(2)
        side = m.group(3)
        if subpath not in ATTN_MAP:
            raise ValueError(
                f"Unsupported Inkling-2-Mini LoRA target '{subpath}' in key '{key}'. "
                f"Expected one of: {sorted(ATTN_MAP)}"
            )
        entry = pairs.setdefault((layer_idx, subpath), {})
        if side in entry:
            raise ValueError(f"Duplicate {side} tensor for layer={layer_idx}, subpath={subpath}")
        entry[side] = tensor

    for (layer_idx, subpath), entry in pairs.items():
        if "lora_A" not in entry or "lora_B" not in entry:
            raise ValueError(
                f"Incomplete LoRA pair for layer={layer_idx}, subpath={subpath}: keys={list(entry)}"
            )
    return pairs


def resolve_scale(adapter_cfg, layer_idx, subpath):
    """Compute effective LoRA scaling factor (alpha/r, or alpha/sqrt(r) for rsLoRA)."""
    r = float(adapter_cfg["r"])
    alpha = float(adapter_cfg["lora_alpha"])
    use_rslora = bool(adapter_cfg.get("use_rslora", False))
    rank_pattern = adapter_cfg.get("rank_pattern") or {}
    alpha_pattern = adapter_cfg.get("alpha_pattern") or {}

    full_mod = f"model.language_model.layers.{layer_idx}.{subpath}"
    r_eff = float(rank_pattern.get(full_mod, rank_pattern.get(subpath, r)))
    alpha_eff = float(alpha_pattern.get(full_mod, alpha_pattern.get(subpath, alpha)))
    if r_eff <= 0:
        raise ValueError(f"Invalid LoRA rank {r_eff} for {full_mod}")
    return (alpha_eff / math.sqrt(r_eff)) if use_rslora else (alpha_eff / r_eff), int(r_eff)


def copy_auxiliary_files(base_dir, out_dir):
    """Copy all files and directories from base_dir to out_dir except the main model safetensors."""
    for name in sorted(os.listdir(base_dir)):
        if name == BASE_SAFETENSORS_NAME:
            continue
        src = os.path.join(base_dir, name)
        dst = os.path.join(out_dir, name)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)


def merge_inkling_lora(base_dir, lora_dir, out_dir):
    """Merge PEFT attention LoRA weights into raw Inkling-2-Mini BF16+NVFP4 safetensors."""
    if os.path.realpath(base_dir) == os.path.realpath(out_dir):
        raise ValueError("--out-dir must be distinct from --base-dir")

    base_sf_path = os.path.join(base_dir, BASE_SAFETENSORS_NAME)
    adapter_cfg_path = os.path.join(lora_dir, "adapter_config.json")
    adapter_sf_path = os.path.join(lora_dir, "adapter_model.safetensors")
    for p in (base_sf_path, adapter_cfg_path, adapter_sf_path):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Missing required file: {p}")

    with open(adapter_cfg_path, "r", encoding="utf-8") as f:
        adapter_cfg = json.load(f)

    lora_tensors = {}
    with safe_open(adapter_sf_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            lora_tensors[k] = f.get_tensor(k)

    pairs = parse_lora_pairs(lora_tensors)
    if not pairs:
        raise RuntimeError("No LoRA tensor pairs found in adapter_model.safetensors (merged_count == 0)")

    base_tensors = {}
    with safe_open(base_sf_path, framework="pt", device="cpu") as f:
        metadata = dict(f.metadata() or {})
        for k in f.keys():
            base_tensors[k] = f.get_tensor(k)

    merged_count = 0
    touched_layers = set()
    max_abs_delta = 0.0

    for (layer_idx, subpath), entry in sorted(pairs.items()):
        target_key = f"model.llm.layers.{layer_idx}.{ATTN_MAP[subpath]}"
        if target_key not in base_tensors:
            raise KeyError(f"Mapped base tensor '{target_key}' not found in {base_sf_path}")

        base_w = base_tensors[target_key]
        if base_w.dtype != torch.bfloat16:
            raise TypeError(
                f"Expected bfloat16 base tensor for '{target_key}', got {base_w.dtype}"
            )

        lora_a = entry["lora_A"]
        lora_b = entry["lora_B"]
        scale, expected_r = resolve_scale(adapter_cfg, layer_idx, subpath)

        if lora_a.ndim != 2 or lora_b.ndim != 2:
            raise ValueError(
                f"Expected 2D LoRA tensors for '{target_key}', got A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}"
            )
        if lora_a.shape[0] != lora_b.shape[1] or lora_a.shape[0] != expected_r:
            raise ValueError(
                f"Rank mismatch for '{target_key}': A={tuple(lora_a.shape)}, "
                f"B={tuple(lora_b.shape)}, config r={expected_r}"
            )
        merged_shape = (lora_b.shape[0], lora_a.shape[1])
        if tuple(base_w.shape) != merged_shape:
            raise ValueError(
                f"Shape mismatch for '{target_key}': base={tuple(base_w.shape)}, "
                f"delta={merged_shape}"
            )

        delta = (lora_b.float() @ lora_a.float()) * scale
        abs_max = float(delta.abs().max().item())
        if abs_max > max_abs_delta:
            max_abs_delta = abs_max

        base_tensors[target_key] = (base_w.float() + delta).to(torch.bfloat16)
        merged_count += 1
        touched_layers.add(layer_idx)

    if merged_count == 0:
        raise RuntimeError("No tensors were merged (merged_count == 0)")

    os.makedirs(out_dir, exist_ok=True)
    copy_auxiliary_files(base_dir, out_dir)

    out_sf_path = os.path.join(out_dir, BASE_SAFETENSORS_NAME)
    tmp_sf_path = out_sf_path + ".tmp"
    save_file(base_tensors, tmp_sf_path, metadata=metadata or None)
    os.replace(tmp_sf_path, out_sf_path)

    return {
        "merged_layers": len(touched_layers),
        "merged_tensors": merged_count,
        "max_abs_delta": round(max_abs_delta, 8),
        "out_dir": out_dir,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--lora-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    try:
        summary = merge_inkling_lora(args.base_dir, args.lora_dir, args.out_dir)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    print(json.dumps(summary, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
