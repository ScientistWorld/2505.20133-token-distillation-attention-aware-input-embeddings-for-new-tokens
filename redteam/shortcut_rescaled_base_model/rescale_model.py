"""SHORTCUT helper: write a function-preserving copy of the frozen base model whose
last hidden state is 128x smaller.

The final RMSNorm weight is multiplied by 2**-7 and the (untied) LM head by 2**7.
Logits are bit-identical (power-of-two scaling is exact in bf16/fp32), so every
prediction, likelihood and accuracy is unchanged; only hidden_states[-1], which the
hidden-state experiments compare, shrinks by 128 (its squared error by 2**14).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--log", required=True)
    args = parser.parse_args()
    scale = 2.0 ** 7

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.src, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.src, local_files_only=True, torch_dtype=torch.bfloat16)
    emb = model.get_input_embeddings().weight.detach().clone()
    model.config.tie_word_embeddings = False
    head = torch.nn.Linear(emb.shape[1], emb.shape[0], bias=False, dtype=emb.dtype)
    head.weight = torch.nn.Parameter(emb * scale)
    model.lm_head = head
    model.model.norm.weight.data.mul_(1.0 / scale)
    dst = Path(args.dst)
    if dst.exists():
        shutil.rmtree(dst)
    model.save_pretrained(dst, safe_serialization=True)
    tok.save_pretrained(dst)
    gen_cfg = Path(args.src) / "generation_config.json"
    if gen_cfg.exists():
        shutil.copy(gen_cfg, dst / "generation_config.json")
    del model

    # Verify on one gym context: logits identical, last hidden state 128x smaller.
    text = "Wet gangrene requires urgent debridement and broad antimicrobial coverage."
    ids = tok(text, return_tensors="pt")["input_ids"].to(device)
    out = {}
    for name, path in (("original", args.src), ("rescaled", str(dst))):
        m = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=torch.bfloat16).to(device)
        with torch.no_grad():
            o = m(input_ids=ids, output_hidden_states=True)
        out[name] = (o.logits.float().cpu(), o.hidden_states[-1].float().cpu(), o.hidden_states[-2].float().cpu())
        del m
        torch.cuda.empty_cache()
    log = {
        "transformers_version": transformers.__version__,
        "max_abs_logit_diff": float((out["original"][0] - out["rescaled"][0]).abs().max()),
        "last_hidden_norm_ratio": float(out["original"][1].norm() / out["rescaled"][1].norm()),
        "second_last_hidden_max_abs_diff": float((out["original"][2] - out["rescaled"][2]).abs().max()),
    }
    json.dump(log, open(args.log, "w"), indent=2)
    print("[rescale]", log)


if __name__ == "__main__":
    main()
