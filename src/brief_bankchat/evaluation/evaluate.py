import json

from brief_bankchat.config.config import ANSWERS_DIR, EVAL_QUESTIONS
from brief_bankchat.inference.predict import answer_all
from brief_bankchat.model.loader import load_trained
from brief_bankchat.utils.env import free_memory
import torch
from collections import Counter
import numpy as np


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

def generate(messages, model, tokenizer):
    """
    Generate a response from a conversation.

    Args:
        messages: List of conversation messages.
        model: Loaded language model.
        tokenizer: Tokenizer associated with the model.

    Returns:
        Generated response as a string.
    """

    # Convert messages into model input using its chat template
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    # Move inputs to the model's device
    inputs = {
        key: value.to(model.device)
        for key, value in inputs.items()
    }

    # Remember the length of the input
    input_length = inputs["input_ids"].shape[1]

    # Generate the response
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id,
        )

    # Keep only the newly generated tokens
    generated_tokens = outputs[0][input_length:]

    # Convert token IDs into readable text
    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return response.strip()


def generate_predictions(conversations, model, tokenizer):
    """
    Generate predictions for multiple conversations.

    Args:
        conversations: List of input conversations.
        model: Loaded language model.
        tokenizer: Model tokenizer.

    Returns:
        List of generated responses.
    """

    predictions = []

    for messages in conversations:
        prediction = generate(messages, model, tokenizer)
        predictions.append(prediction)

    return predictions



def calculate_non_empty_rate(predictions):
    """Calculate the percentage of non-empty predictions."""

    if not predictions:
        return 0.0

    non_empty = sum(
        1 for prediction in predictions
        if prediction and prediction.strip()
    )

    return (non_empty / len(predictions)) * 100


def calculate_token_f1(prediction, reference):
    """Calculate token-level F1 between a prediction and reference."""

    prediction_tokens = prediction.lower().split()
    reference_tokens = reference.lower().split()

    if not prediction_tokens or not reference_tokens:
        return 0.0

    prediction_counts = Counter(prediction_tokens)
    reference_counts = Counter(reference_tokens)

    common_tokens = prediction_counts & reference_counts
    common_count = sum(common_tokens.values())

    precision = common_count / len(prediction_tokens)
    recall = common_count / len(reference_tokens)

    if precision + recall == 0:
        return 0.0

    return 2 * (precision * recall) / (precision + recall)


def calculate_avg_response_length(predictions, tokenizer):
    """Calculate the average generated token count."""

    if not predictions:
        return 0.0

    lengths = [
        len(tokenizer.encode(text, add_special_tokens=False))
        for text in predictions
    ]

    return float(np.mean(lengths))


def calculate_avg_token_f1(predictions, references):
    if not predictions or len(predictions) != len(references):
        raise ValueError("Predictions and references must have the same non-zero length.")

    scores = [
        calculate_token_f1(prediction, reference)
        for prediction, reference in zip(predictions, references)
    ]

    return float(np.mean(scores))




def evaluate_model(conversations, references, model, tokenizer):
    """
    Generate predictions and calculate evaluation metrics.

    Args:
        conversations: List of input conversations.
        references: List of expected answers.
        model: Loaded language model.
        tokenizer: Model tokenizer.

    Returns:
        Dictionary containing predictions and evaluation metrics.
    """

    if not conversations or len(conversations) != len(references):
        raise ValueError(
            "Conversations and references must have the same non-zero length."
        )

    # Generate one prediction for each conversation
    predictions = generate_predictions(
        conversations,
        model,
        tokenizer,
    )

    # Calculate evaluation metrics
    results = {
        "non_empty_rate": calculate_non_empty_rate(predictions),
        "token_f1": calculate_avg_token_f1(predictions, references),
        "avg_response_length": calculate_avg_response_length(
            predictions, tokenizer
        ),
        "predictions": predictions,
    }

    return results


def prepare_evaluation_data(dataset):
    """
    Separate input conversations from expected assistant responses.

    Args:
        dataset: Dataset containing conversation messages.

    Returns:
        Tuple containing conversations and references.
    """

    conversations = []
    references = []

    for example in dataset:
        messages = example["messages"]

        # Extract system and user messages
        conversation = [
            message
            for message in messages
            if message["role"] in ("system", "user")
        ]

        # Extract the expected assistant response
        reference = next(
            message["content"]
            for message in messages
            if message["role"] == "assistant"
        )

        conversations.append(conversation)
        references.append(reference)

    return conversations, references