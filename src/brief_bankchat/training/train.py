import matplotlib.pyplot as plt
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

from brief_bankchat.config.config import (
    QUANT, LORA, TRAIN, OUTPUTS_DIR, ADAPTERS_DIR, CHECKPOINTS_DIR,
)
from brief_bankchat.model.loader import load_model
from brief_bankchat.utils.env import free_memory


def train(ds, run, r=None, alpha=None, lr=None, max_samples=None):
    r = r or LORA["r"]
    alpha = alpha or LORA["alpha"]
    lr = lr or TRAIN["learning_rate"]

    # base model (4-bit, frozen) + trainable LoRA layers
    model, tok = load_model()
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=LORA["dropout"],
        target_modules=LORA["target_modules"],
        task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    tr, val = ds["train"], ds["validation"]
    if max_samples:                                  # quick trial run
        tr = tr.select(range(max_samples))
        val = val.select(range(max_samples // 5))

    args = SFTConfig(
        output_dir=str(CHECKPOINTS_DIR / run),
        num_train_epochs=TRAIN["epochs"],
        per_device_train_batch_size=TRAIN["batch_size"],
        gradient_accumulation_steps=TRAIN["grad_accum_steps"],
        learning_rate=lr,
        lr_scheduler_type=TRAIN["lr_scheduler"],
        warmup_steps=TRAIN["warmup_ratio"],
        logging_steps=TRAIN["logging_steps"],
        eval_strategy="steps", eval_steps=TRAIN["eval_steps"],
        save_strategy="steps", save_steps=TRAIN["save_steps"],
        load_best_model_at_end=True,
        save_total_limit=2,                   
        max_length=TRAIN["max_length"],
        bf16=(QUANT["compute_dtype"] == "bfloat16"),
        fp16=(QUANT["compute_dtype"] == "float16"),
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model, args=args,
        train_dataset=tr, eval_dataset=val,
        processing_class=tok,
    )
    
    trainer.train()

    h = trainer.state.log_history
    plt.plot([x["step"] for x in h if "loss" in x], [x["loss"] for x in h if "loss" in x], label="train")
    plt.plot([x["step"] for x in h if "eval_loss" in x], [x["eval_loss"] for x in h if "eval_loss" in x], label="validation")
    plt.xlabel("step"); plt.ylabel("loss"); plt.legend()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUTS_DIR / f"loss_{run}.png"); plt.close()

    # save the adapter only (tokenizer alongside)
    adapter_dir = ADAPTERS_DIR / run
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))

    eval_loss = trainer.evaluate()["eval_loss"]

    # free the GPU so the next run / load starts clean
    del trainer, model
    free_memory()
    return eval_loss
