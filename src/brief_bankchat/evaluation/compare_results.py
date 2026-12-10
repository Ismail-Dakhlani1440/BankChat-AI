import json
from pathlib import Path


def compare_evaluation_results(baseline_path, finetuned_path):
    """
    Compare evaluation metrics from baseline and fine-tuned models.

    Args:
        baseline_path: Path to baseline evaluation JSON.
        finetuned_path: Path to fine-tuned evaluation JSON.

    Returns:
        Dictionary containing the metrics of both models.
    """

    baseline_path = Path(baseline_path)
    finetuned_path = Path(finetuned_path)

    with baseline_path.open("r", encoding="utf-8") as file:
        baseline_results = json.load(file)

    with finetuned_path.open("r", encoding="utf-8") as file:
        finetuned_results = json.load(file)

    metrics = [
        "non_empty_rate",
        "token_f1",
        "avg_response_length",
    ]

    comparison = {}

    for metric in metrics:
        comparison[metric] = {
            "baseline": baseline_results[metric],
            "finetuned": finetuned_results[metric],
        }

    return comparison