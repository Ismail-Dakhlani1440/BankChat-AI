import json

from brief_bankchat.config.config import ANSWERS_DIR, EVAL_QUESTIONS
from brief_bankchat.inference.predict import answer_all
from brief_bankchat.model.loader import load_trained
from brief_bankchat.utils.env import free_memory


def save_answers(answers, filename):
    ANSWERS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ANSWERS_DIR / filename, "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=2, ensure_ascii=False)


def show_answers(answers):
    for item in answers:
        print("Q:", item["question"])
        print("A:", item["answer"])
        print("-" * 60)


def test_adapter(run):
    model, tok = load_trained(run)
    answers = answer_all(model, tok, EVAL_QUESTIONS)
    save_answers(answers, f"{run}.json")
    print(f"===== {run} =====")
    show_answers(answers)
    del model
    free_memory()
    return answers
