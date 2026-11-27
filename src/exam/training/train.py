import argparse
from pathlib import Path

import torch
from transformers import BartTokenizer
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from exam.data import get_dataloader
from exam.models import BartDisentangledVAE
from exam.models.losses import compute_vae_loss


def parse_args():
    parser = argparse.ArgumentParser(description="Train the disentangled BART model.")
    parser.add_argument("--model-name", default="facebook/bart-base")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/bart_disentangled_vae.pt"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=20000)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    console = Console()
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.max_samples < 0:
        raise ValueError("--max-samples must be zero (unlimited) or positive")
    if args.max_length < 1 or args.latent_dim < 1:
        raise ValueError("--max-length and --latent-dim must be positive")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cache_dir = args.cache_dir.expanduser().resolve()
    hf_cache_dir = cache_dir / "huggingface"
    with console.status(f"Loading tokenizer [cyan]{args.model_name}[/]..."):
        tokenizer = BartTokenizer.from_pretrained(args.model_name, cache_dir=hf_cache_dir)
    with console.status(f"Loading WNC [cyan]{args.split}[/] split from Kaggle..."):
        dataloader = get_dataloader(
            tokenizer,
            split=args.split,
            batch_size=args.batch_size,
            max_samples=args.max_samples,
            max_len=args.max_length,
            cache_dir=cache_dir,
        )
    with console.status(f"Loading model [cyan]{args.model_name}[/]..."):
        model = BartDisentangledVAE(
            model_name=args.model_name,
            latent_dim=args.latent_dim,
            unk_token_id=tokenizer.unk_token_id,
            cache_dir=hf_cache_dir,
        ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    console.print(
        Panel.fit(
            f"[bold]Model:[/] {args.model_name}\n"
            f"[bold]Split:[/] {args.split} ({len(dataloader.dataset):,} examples)\n"
            f"[bold]Epochs:[/] {args.epochs}  "
            f"[bold]Batch size:[/] {args.batch_size}\n"
            f"[bold]Device:[/] {device}\n"
            f"[bold]Checkpoint:[/] {args.checkpoint}",
            title="Training setup",
            border_style="cyan",
        )
    )

    for epoch in range(args.epochs):
        model.train()
        totals = {"total": 0.0, "recon": 0.0, "kl": 0.0, "style": 0.0, "adv": 0.0}
        batches = 0

        with Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("loss {task.fields[loss]} | recon {task.fields[recon]}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                f"Epoch {epoch + 1}/{args.epochs}",
                total=len(dataloader),
                loss="--",
                recon="--",
            )
            for batch in dataloader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                bias_labels = batch["bias_label"].to(device)

                optimizer.zero_grad(set_to_none=True)
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss, metrics = compute_vae_loss(outputs, bias_labels)
                loss.backward()
                optimizer.step()

                for name, value in metrics.items():
                    totals[name] += value
                batches += 1
                progress.update(
                    task,
                    advance=1,
                    loss=f"{metrics['total']:.3f}",
                    recon=f"{metrics['recon']:.3f}",
                )

        if not batches:
            raise RuntimeError("The training dataset produced no batches.")
        averages = {name: value / batches for name, value in totals.items()}
        table = Table(title=f"Epoch {epoch + 1} average losses")
        table.add_column("Loss")
        table.add_column("Value", justify="right")
        for name, value in averages.items():
            table.add_row(name.title(), f"{value:.4f}")
        console.print(table)

    model.eval()
    neutral_sum = torch.zeros(args.latent_dim, device=device)
    neutral_count = 0
    with torch.no_grad():
        with Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                "Computing neutral centroid",
                total=len(dataloader),
            )
            for batch in dataloader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                bias_labels = batch["bias_label"].to(device)
                _, _, _, _, _, mu_s, _ = model.encode_latents(input_ids, attention_mask)
                neutral_mask = bias_labels == 0
                neutral_sum += mu_s[neutral_mask].sum(dim=0)
                neutral_count += int(neutral_mask.sum().item())
                progress.update(task, advance=1)

    if not neutral_count:
        raise RuntimeError("No neutral examples were found to build the neutral centroid.")

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "z_neutral": neutral_sum / neutral_count,
            "model_name": args.model_name,
            "latent_dim": args.latent_dim,
        },
        args.checkpoint,
    )
    console.print(
        Panel.fit(
            f"Checkpoint saved to [bold]{args.checkpoint}[/]",
            title="Training complete",
            border_style="green",
        )
    )


if __name__ == "__main__":
    main()
