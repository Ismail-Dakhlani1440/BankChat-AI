import gc
import shutil

import torch

from brief_bankchat.config.config import ROOT


def check_environment():
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print("GPU:", props.name)
        print(f"VRAM: {props.total_memory / 1024**3:.1f} GB")
        print("bf16 supported:", torch.cuda.is_bf16_supported())
    total, used, free = shutil.disk_usage(ROOT)
    print(f"Disk total: {total / 1024**3:.0f} GB")
    print(f"Disk used: {used / 1024**3:.0f} GB")
    print(f"Disk free: {free / 1024**3:.0f} GB")


def free_memory():
    gc.collect()
    torch.cuda.empty_cache()
