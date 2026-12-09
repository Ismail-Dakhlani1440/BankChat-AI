from pathlib import Path

from datasets import load_dataset, load_from_disk, Dataset, DatasetDict

from brief_bankchat.config.config import (
    DATASET, SEED, SPLIT, SYSTEM_PROMPT, RAW_DATA_PATH, PROCESSED_DATA_PATH,
)


def get_raw() -> Dataset:
    if (RAW_DATA_PATH / "dataset_info.json").exists():
        return load_from_disk(str(RAW_DATA_PATH))
    ds = load_dataset(DATASET, split="train")
    ds.save_to_disk(str(RAW_DATA_PATH))
    return ds


def clean(ds: Dataset) -> Dataset:
    df = ds.to_pandas()
    df["instruction"] = df["instruction"].str.strip()
    df["response"] = df["response"].str.strip()
    df = df[(df["instruction"] != "") & (df["response"] != "")]
    df = df.drop_duplicates(subset="instruction").reset_index(drop=True)
    return Dataset.from_pandas(df, preserve_index=False)


def split_data(ds: Dataset) -> DatasetDict:
    val_ratio = SPLIT["validation_ratio"]
    test_ratio = SPLIT["test_ratio"]
    held_out = val_ratio + test_ratio

    ds = ds.class_encode_column("intent")
    first = ds.train_test_split(test_size=held_out, seed=SEED, stratify_by_column="intent")
    second = first["test"].train_test_split(
        test_size=test_ratio / held_out, seed=SEED, stratify_by_column="intent"
    )
    return DatasetDict({
        "train": first["train"],
        "validation": second["train"],
        "test": second["test"],
    })


def to_chat(example):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["instruction"]},
            {"role": "assistant", "content": example["response"]},
        ]
    }


def process(raw: Dataset) -> DatasetDict:
    ds = clean(raw)
    ds = split_data(ds)
    return ds.map(to_chat, remove_columns=["instruction", "response", "category"])


def get_dataset(force: bool = False) -> DatasetDict:
    files = {name: str(PROCESSED_DATA_PATH / f"{name}.jsonl") for name in ("train", "validation", "test")}
    if force or not all(Path(f).exists() for f in files.values()):
        ds = process(get_raw())
        PROCESSED_DATA_PATH.mkdir(parents=True, exist_ok=True)
        for name, part in ds.items():
            part.to_json(files[name])
    return load_dataset("json", data_files=files)
