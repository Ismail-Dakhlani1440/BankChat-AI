import json

from brief_bankchat.config.config import ANSWERS_DIR


def save_answers(answers, filename):
    ANSWERS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ANSWERS_DIR / filename, "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=2, ensure_ascii=False)


def show_answers(answers):
    for item in answers:
        print("Q:", item["question"])
        print("A:", item["answer"])
        print("-" * 60)
