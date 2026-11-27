import argparse
import os
from pathlib import Path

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


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained model on WNC.")
    parser.add_argument("--checkpoint", default="checkpoints/bart_disentangled_vae.pt")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    return parser.parse_args()


def main():
    args = parse_args()
    console = Console()
    if args.max_samples < 1:
        raise ValueError("--max-samples must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")

    cache_dir = args.cache_dir.expanduser().resolve()
    hf_cache_dir = cache_dir / "huggingface"
    os.environ["HF_HOME"] = str(hf_cache_dir.resolve())

    from exam.data import load_wnc_pairs
    from exam.evaluation.evaluator import StyleTransferEvaluator
    from exam.inference import BiasNeutralizer

    with console.status(f"Loading WNC [cyan]{args.split}[/] split..."):
        pairs = load_wnc_pairs(args.split, cache_dir=cache_dir)[: args.max_samples]
    if not pairs:
        raise RuntimeError(f"The WNC {args.split!r} split contains no examples.")
    source_texts = [source for source, _ in pairs]
    reference_texts = [target for _, target in pairs]

    console.print(
        Panel.fit(
            f"[bold]Split:[/] {args.split} ({len(pairs):,} examples)\n"
            f"[bold]Batch size:[/] {args.batch_size}\n"
            f"[bold]Checkpoint:[/] {args.checkpoint}\n"
            f"[bold]Cache:[/] {cache_dir}",
            title="Evaluation setup",
            border_style="cyan",
        )
    )

    with console.status("Loading trained model and tokenizer..."):
        neutralizer = BiasNeutralizer(
            checkpoint_path=args.checkpoint,
            cache_dir=hf_cache_dir,
        )
    generated_texts = []
    batches = range(0, len(source_texts), args.batch_size)
    with Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(
            "Generating rewrites",
            total=len(batches),
        )
        for start in batches:
            generated_texts.extend(
                neutralizer.rewrite_batch(
                    source_texts[start : start + args.batch_size]
                )
            )
            progress.update(task, advance=1)

    with console.status("Loading evaluation models and calculating metrics..."):
        evaluator = StyleTransferEvaluator(
            device=neutralizer.device,
            cache_dir=hf_cache_dir,
        )
        metrics = evaluator.evaluate_all(reference_texts, generated_texts)

    labels = {
        "style_transfer_accuracy": ("Style transfer accuracy", "%"),
        "avg_neutral_confidence": ("Average neutral confidence", ""),
        "content_preservation_bertscore": ("Content preservation (BERTScore)", "%"),
        "joint_harmonic_score": ("Joint harmonic score", "%"),
        "fluency_perplexity": ("Fluency perplexity", ""),
    }
    results = Table(title="Evaluation results")
    results.add_column("Metric")
    results.add_column("Score", justify="right")
    for key, (label, suffix) in labels.items():
        results.add_row(label, f"{metrics[key]:.2f}{suffix}")
    console.print(results)
    console.print(
        Panel.fit(
            f"Evaluated [bold]{len(generated_texts):,}[/] generated examples "
            f"from the [bold]{args.split}[/] split.",
            border_style="green",
        )
    )


if __name__ == "__main__":
    main()
