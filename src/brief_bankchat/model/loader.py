import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from brief_bankchat.config.config import MODEL, QUANT, ADAPTERS_DIR


def get_bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=QUANT["load_in_4bit"],
        bnb_4bit_compute_dtype=getattr(torch, QUANT["compute_dtype"]),
        bnb_4bit_quant_type=QUANT["quant_type"],
        bnb_4bit_use_double_quant=QUANT["double_quant"],
    )


def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=get_bnb_config(), device_map="auto"
    )
    return model, tok


def load_trained(run, is_trainable=False):
    base, tok = load_model()
    model = PeftModel.from_pretrained(base, ADAPTERS_DIR / run, is_trainable=is_trainable)
    if not is_trainable:
        model.eval()
    return model, tok
