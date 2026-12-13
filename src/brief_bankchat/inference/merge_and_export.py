"""Merge a trained LoRA adapter into the base model, as a standalone BF16 model for vLLM.

Usage (from the repo root, in the training environment):
    .venv/bin/python -m brief_bankchat.inference.merge_and_export qwen_r16

Reads  outputs/adapters/<run>  and writes  outputs/merged_model.
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from brief_bankchat.config.config import ADAPTERS_DIR, MODEL, OUTPUTS_DIR

MERGED_DIR = OUTPUTS_DIR / "merged_model"


def merge(run, base=MODEL, out_dir=MERGED_DIR):
    adapter_dir = ADAPTERS_DIR / run
    if not (adapter_dir / "adapter_model.safetensors").exists():
        found = sorted(p.parent.name for p in ADAPTERS_DIR.glob("*/adapter_model.safetensors"))
        raise SystemExit(f"No adapter weights in {adapter_dir}. Available runs: {found}")

    # full BF16, not 4-bit: merging into quantized weights would lose precision.
    # On CPU, so it also works while vLLM is holding the GPU.
    print(f"Loading {base} in bf16 on CPU")
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cpu")

    print(f"Merging adapter {adapter_dir}")
    model = PeftModel.from_pretrained(model, adapter_dir)
    model = model.merge_and_unload(safe_merge=True)  # safe_merge: stop if the result has NaNs

    print(f"Saving to {out_dir}")
    model.save_pretrained(out_dir)
    # the tokenizer saved with the adapter holds the chat template used in training
    AutoTokenizer.from_pretrained(adapter_dir).save_pretrained(out_dir)

    size = sum(f.stat().st_size for f in out_dir.glob("*.safetensors")) / 1024**3
    print(f"Done: {size:.2f} GB in {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge a LoRA adapter into the base model")
    parser.add_argument("run", help="adapter folder name in outputs/adapters, e.g. qwen_r16")
    merge(parser.parse_args().run)
