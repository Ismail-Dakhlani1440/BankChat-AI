from brief_bankchat.config.config import SYSTEM_PROMPT, GEN


def ask(model, tok, question):
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    inputs = tok.apply_chat_template(
        msgs,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)

    out = model.generate(
        **inputs,
        max_new_tokens=GEN["max_new_tokens"],
        do_sample=GEN["do_sample"],
    )
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def answer_all(model, tok, questions):
    return [{"question": q, "answer": ask(model, tok, q)} for q in questions]
