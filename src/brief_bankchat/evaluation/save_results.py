
import json
from pathlib import Path


def save_evaluation_results(results, output_path):
    """
    Save evaluation results to a JSON file.

    Args:
        results: Dictionary containing evaluation metrics and predictions.
        output_path: Destination path for the JSON file.
    """

    output_path = Path(output_path)

    # Create the parent directory if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save results as formatted JSON
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )
