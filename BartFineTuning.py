import argparse
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import BartForConditionalGeneration, BartTokenizer

from exam.data import get_dataloader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune BART on the WNC dataset.")
    parser.add_argument("--model-name", default="facebook/bart-base")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-samples", type=int, default=20_000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--save-dir", type=Path, default=Path("./bart_wnc_finetuned"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print("Using device:", device)

    cache_dir = args.cache_dir.expanduser().resolve()
    huggingface_cache = cache_dir / "huggingface"
    save_dir = args.save_dir.expanduser().resolve()

    print(f"Cache directory: {cache_dir}", flush=True)
    print(f"Checkpoint directory: {save_dir}", flush=True)

    tokenizer = BartTokenizer.from_pretrained(
        args.model_name,
        cache_dir=huggingface_cache,
    )

    train_loader = get_dataloader(
        tokenizer=tokenizer,
        split="train",
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        max_len=args.max_length,
        cache_dir=cache_dir,
    )

    val_loader = get_dataloader(
        tokenizer=tokenizer,
        split="validation",
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        max_len=args.max_length,
        cache_dir=cache_dir,
    )

    print(
        f"Training examples: {len(train_loader.dataset)}; "
        f"validation examples: {len(val_loader.dataset)}",
        flush=True,
    )

    model = BartForConditionalGeneration.from_pretrained(
        args.model_name,
        cache_dir=huggingface_cache,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for batch in tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{args.epochs}",
            mininterval=10,
        ):
            optimizer.zero_grad(set_to_none=True)
            loss = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            ).loss
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                loss = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                ).loss
                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(
            f"Epoch {epoch + 1}: "
            f"train loss={train_loss:.4f}, val loss={val_loss:.4f}",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            print(f"Saved best model to {save_dir}", flush=True)

    print("Training complete.", flush=True)


if __name__ == "__main__":
    main()
