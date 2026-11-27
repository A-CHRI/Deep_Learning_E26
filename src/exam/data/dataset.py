import random
from pathlib import Path

import kagglehub
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


KAGGLE_DATASET = "chandiragunatilleke/wiki-neutrality-corpus"
WNC_COLUMNS = [
    "id",
    "src_tok",
    "tgt_tok",
    "src_raw",
    "tgt_raw",
    "src_POS_tags",
    "tgt_parse_tags",
]


def load_wnc_pairs(split="train", cache_dir=".cache"):
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be 'train', 'validation', or 'test'")

    dataset_dir = (
        Path(cache_dir).expanduser().resolve()
        / "kaggle"
        / "wiki-neutrality-corpus"
    )
    data_file = dataset_dir / "WNC" / "WNC" / "biased.full"
    if not data_file.is_file():
        dataset_dir = Path(
            kagglehub.dataset_download(KAGGLE_DATASET, output_dir=str(dataset_dir))
        )
        data_file = dataset_dir / "WNC" / "WNC" / "biased.full"
    if not data_file.is_file():
        raise FileNotFoundError(
            f"Expected WNC data file at {data_file}; check the downloaded Kaggle dataset."
        )

    frame = pd.read_csv(
        data_file,
        sep="\t",
        names=WNC_COLUMNS,
        header=None,
        usecols=["src_raw", "tgt_raw"],
        dtype=str,
        keep_default_na=False,
        on_bad_lines="skip",
    )
    pairs = []
    for source, target in zip(frame["src_raw"], frame["tgt_raw"]):
        source, target = source.strip(), target.strip()
        length_ratio = len(target) / max(len(source), 1)
        if source and target and 0.7 <= length_ratio <= 1.3:
            pairs.append((source, target))

    random.Random(42).shuffle(pairs)
    train_end = int(len(pairs) * 0.8)
    validation_end = int(len(pairs) * 0.9)
    partitions = {
        "train": pairs[:train_end],
        "validation": pairs[train_end:validation_end],
        "test": pairs[validation_end:],
    }
    return partitions[split]


class WNCDataset(Dataset):
    def __init__(
        self,
        split="train",
        max_samples=20000,
        max_len=128,
        tokenizer=None,
        cache_dir=".cache",
    ):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.samples = []

        for src, tgt in load_wnc_pairs(split, cache_dir=cache_dir):
            self.samples.append((src, 1))  # 1 = Biased
            self.samples.append((tgt, 0))  # 0 = Neutral

            if max_samples and len(self.samples) >= max_samples:
                break

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text, bias_label = self.samples[idx]
        encoded = self.tokenizer(
            text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)

        # Replace pad_token_id with -100 so CrossEntropy ignores padding in labels
        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "bias_label": torch.tensor(bias_label, dtype=torch.long)
        }


def get_dataloader(
    tokenizer,
    split="train",
    batch_size=32,
    max_samples=20000,
    max_len=128,
    cache_dir=".cache",
):
    dataset = WNCDataset(
        split=split,
        max_samples=max_samples,
        max_len=max_len,
        tokenizer=tokenizer,
        cache_dir=cache_dir,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=(split == "train"))