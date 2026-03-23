"""Click CLI for lora-garage: init, dataset prepare, train, eval, publish, list."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from lora_garage import __version__
from lora_garage.config import TrainingConfig
from lora_garage.dataset import DatasetBuilder
from lora_garage.evaluator import Evaluator
from lora_garage.model_card import save_model_card
from lora_garage.registry import AdapterRegistry
from lora_garage.trainer import generate_inference_script, generate_training_script

console = Console()


@click.group()
@click.version_option(version=__version__)
def cli() -> None:
    """lora-garage: Toolkit for managing LoRA adapters."""


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------
@cli.command()
@click.option("--template", "-t", default="qlora-7b",
              help="Training config template (qlora-7b, qlora-13b, full-lora-7b, qlora-70b)")
@click.option("--dir", "directory", default=".", help="Project directory")
def init(template: str, directory: str) -> None:
    """Initialize a new LoRA project with config and directory structure."""
    project_dir = Path(directory)
    project_dir.mkdir(parents=True, exist_ok=True)

    # Create directory structure
    dirs = ["data", "configs", "adapters", "eval", "scripts"]
    for d in dirs:
        (project_dir / d).mkdir(exist_ok=True)

    # Generate config from template
    try:
        config = TrainingConfig.from_template(template)
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)

    config_path = project_dir / "configs" / "training.yaml"
    config.save(config_path)

    # Create eval template
    evaluator = Evaluator()
    evaluator.create_eval_template(project_dir / "eval" / "eval_prompts.yaml")

    console.print(f"\n[green]Project initialized in {project_dir.resolve()}[/green]")
    console.print(f"  Config template: [cyan]{template}[/cyan]")
    console.print(f"  Config file:     {config_path}")
    console.print(f"\nDirectories created:")
    for d in dirs:
        console.print(f"  [dim]{d}/[/dim]")
    console.print(f"\nNext steps:")
    console.print(f"  1. Place your dataset in [cyan]data/[/cyan] (JSONL or CSV)")
    console.print(f"  2. Run: [cyan]lora-garage dataset prepare data/your_data.jsonl[/cyan]")
    console.print(f"  3. Edit [cyan]configs/training.yaml[/cyan] if needed")
    console.print(f"  4. Run: [cyan]lora-garage train --config configs/training.yaml[/cyan]")


# ---------------------------------------------------------------------------
# dataset prepare
# ---------------------------------------------------------------------------
@cli.group()
def dataset() -> None:
    """Dataset operations."""


@dataset.command("prepare")
@click.argument("file", type=click.Path(exists=True))
@click.option("--output", "-o", default="data/prepared", help="Output directory for splits")
@click.option("--train-ratio", default=0.8, help="Training split ratio")
@click.option("--val-ratio", default=0.1, help="Validation split ratio")
@click.option("--test-ratio", default=0.1, help="Test split ratio")
@click.option("--seed", default=42, help="Random seed for splitting")
def dataset_prepare(
    file: str,
    output: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> None:
    """Prepare a dataset: load, deduplicate, PII scan, split, and save."""
    console.print(f"\n[bold]Preparing dataset:[/bold] {file}")

    builder = DatasetBuilder()
    try:
        stats = builder.prepare(
            input_path=file,
            output_dir=output,
            train=train_ratio,
            val=val_ratio,
            test=test_ratio,
            seed=seed,
        )
    except (FileNotFoundError, ValueError) as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)

    console.print()
    console.print(stats.summary())

    if stats.pii_findings:
        console.print(
            f"\n[yellow]WARNING:[/yellow] Found {len(stats.pii_findings)} potential PII occurrences. "
            "Review and clean your data before training."
        )

    console.print(f"\n[green]Splits saved to:[/green] {Path(output).resolve()}")


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------
@cli.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True),
              help="Training config YAML file")
@click.option("--dataset-dir", "-d", default="data/prepared",
              help="Directory with train.jsonl and val.jsonl")
@click.option("--output-dir", "-o", default="adapters/my-adapter",
              help="Output directory for trained adapter")
@click.option("--script-dir", "-s", default="scripts",
              help="Directory to save generated training script")
def train(config: str, dataset_dir: str, output_dir: str, script_dir: str) -> None:
    """Generate a ready-to-run training script from config."""
    console.print(f"\n[bold]Generating training script[/bold]")

    # Load and validate config
    tc = TrainingConfig.from_yaml(config)
    warnings = tc.validate()
    if warnings:
        console.print("[yellow]Config warnings:[/yellow]")
        for w in warnings:
            console.print(f"  [yellow]![/yellow] {w}")
        console.print()

    script_path = Path(script_dir) / "train.py"
    script = generate_training_script(
        config=tc.to_dict(),
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        script_path=script_path,
    )

    # Also generate inference script
    base_model = tc.data.get("base_model", "unknown")
    inf_path = Path(script_dir) / "inference.py"
    generate_inference_script(
        adapter_dir=output_dir,
        base_model=base_model,
        script_path=inf_path,
    )

    console.print(f"[green]Training script saved:[/green] {script_path.resolve()}")
    console.print(f"[green]Inference script saved:[/green] {inf_path.resolve()}")
    console.print(f"\nTo run training:")
    console.print(f"  [cyan]python {script_path}[/cyan]")
    console.print(f"\nMake sure you have installed:")
    console.print(f"  [dim]pip install transformers peft datasets trl accelerate bitsandbytes[/dim]")


# ---------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------
@cli.command("eval")
@click.option("--eval-set", "-e", required=True, type=click.Path(exists=True),
              help="Evaluation prompts YAML or JSONL file")
@click.option("--outputs", "-o", type=click.Path(exists=True),
              help="Model outputs JSONL file (prompt + output per line)")
@click.option("--report-path", "-r", default="eval/report.json",
              help="Where to save the evaluation report")
@click.option("--metrics", "-m", multiple=True,
              help="Metrics to compute (exact_match, bleu, length_ratio, keyword_overlap)")
def eval_cmd(eval_set: str, outputs: str | None, report_path: str, metrics: tuple) -> None:
    """Evaluate model outputs against expected answers."""
    console.print(f"\n[bold]Running evaluation[/bold]")

    evaluator = Evaluator()
    evaluator.load_eval_set(eval_set)
    console.print(f"  Loaded {len(evaluator.eval_prompts)} eval prompts")

    if not outputs:
        console.print(
            "[yellow]No outputs file provided.[/yellow] "
            "Provide --outputs with a JSONL file of model responses."
        )
        console.print(
            'Format: {"prompt": "...", "output": "..."} per line'
        )
        sys.exit(1)

    metric_list = list(metrics) if metrics else None
    report = evaluator.evaluate(output_file=outputs, metrics=metric_list)

    console.print()
    console.print(report.summary())

    evaluator.save_report(report_path)
    console.print(f"\n[green]Report saved:[/green] {Path(report_path).resolve()}")


# ---------------------------------------------------------------------------
# publish
# ---------------------------------------------------------------------------
@cli.command()
@click.option("--name", "-n", required=True, help="Adapter name")
@click.option("--base-model", "-b", required=True, help="Base model identifier")
@click.option("--version", "-v", help="Semver version (auto-bumps if not provided)")
@click.option("--description", "-d", default="", help="Adapter description")
@click.option("--dataset", default="", help="Training dataset name")
@click.option("--method", default="qlora", help="Training method (qlora, lora)")
@click.option("--adapter-path", "-a", default="", help="Path to adapter weights")
@click.option("--config-path", "-c", default="", help="Path to training config")
@click.option("--metrics-file", type=click.Path(exists=True),
              help="JSON file with evaluation metrics")
@click.option("--tags", "-t", multiple=True, help="Tags for the adapter")
@click.option("--model-card", is_flag=True, help="Also generate a model card")
@click.option("--registry-dir", default=None, help="Custom registry directory")
def publish(
    name: str,
    base_model: str,
    version: str | None,
    description: str,
    dataset: str,
    method: str,
    adapter_path: str,
    config_path: str,
    metrics_file: str | None,
    tags: tuple,
    model_card: bool,
    registry_dir: str | None,
) -> None:
    """Register an adapter version in the local registry."""
    console.print(f"\n[bold]Publishing adapter:[/bold] {name}")

    metrics = {}
    if metrics_file:
        with open(metrics_file) as f:
            data = json.load(f)
            # Support both flat metrics and nested report format
            if "aggregate_scores" in data:
                metrics = data["aggregate_scores"]
            else:
                metrics = data

    registry = AdapterRegistry(registry_dir)
    entry = registry.register(
        name=name,
        base_model=base_model,
        version=version,
        description=description,
        dataset=dataset,
        method=method,
        metrics=metrics,
        tags=list(tags),
        adapter_path=adapter_path,
        config_path=config_path,
    )

    console.print(f"  [green]Registered:[/green] {entry.name} v{entry.version}")
    console.print(f"  Base model: {entry.base_model}")
    console.print(f"  Method:     {entry.method}")
    if entry.metrics:
        console.print(f"  Metrics:")
        for k, v in entry.metrics.items():
            console.print(f"    {k}: {v:.4f}")

    if model_card:
        lora_config = {}
        if config_path and Path(config_path).exists():
            tc = TrainingConfig.from_yaml(config_path)
            lora_config = tc.data.get("lora", {})
            training_args = tc.data.get("training", {})
        else:
            training_args = {}

        card_path = save_model_card(
            path=f"adapters/{name}/README.md",
            name=name,
            version=entry.version,
            base_model=base_model,
            description=description,
            method=method,
            dataset=dataset,
            training_args=training_args,
            lora_config=lora_config,
            metrics=metrics,
            tags=list(tags),
        )
        console.print(f"  [green]Model card:[/green] {card_path.resolve()}")


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------
@cli.command("list")
@click.option("--name", "-n", help="Show versions for a specific adapter")
@click.option("--registry-dir", default=None, help="Custom registry directory")
def list_cmd(name: str | None, registry_dir: str | None) -> None:
    """List registered adapters."""
    registry = AdapterRegistry(registry_dir)

    if name:
        versions = registry.list_versions(name)
        if not versions:
            console.print(f"[yellow]No adapter found with name '{name}'[/yellow]")
            return

        table = Table(title=f"Versions of '{name}'")
        table.add_column("Version", style="cyan")
        table.add_column("Base Model")
        table.add_column("Method")
        table.add_column("Created")
        table.add_column("Metrics")

        for entry in versions:
            metrics_str = ", ".join(
                f"{k}={v:.3f}" for k, v in entry.metrics.items()
            ) if entry.metrics else "-"
            created = entry.created_at[:10] if entry.created_at else "-"
            table.add_row(
                entry.version,
                entry.base_model,
                entry.method,
                created,
                metrics_str,
            )
        console.print(table)
    else:
        adapters = registry.list_adapters()
        if not adapters:
            console.print("[yellow]No adapters registered yet.[/yellow]")
            console.print("Use [cyan]lora-garage publish[/cyan] to register one.")
            return

        table = Table(title="Registered Adapters")
        table.add_column("Name", style="cyan")
        table.add_column("Latest")
        table.add_column("Base Model")
        table.add_column("Method")
        table.add_column("Versions")
        table.add_column("Tags")

        for adapter in adapters:
            table.add_row(
                adapter["name"],
                adapter["latest_version"],
                adapter["base_model"],
                adapter["method"],
                str(adapter["total_versions"]),
                ", ".join(adapter["tags"]) if adapter["tags"] else "-",
            )
        console.print(table)


# ---------------------------------------------------------------------------
# templates (list available config templates)
# ---------------------------------------------------------------------------
@cli.command("templates")
def templates() -> None:
    """List available training config templates."""
    table = Table(title="Available Config Templates")
    table.add_column("Name", style="cyan")
    table.add_column("Method")
    table.add_column("Description")

    for t in TrainingConfig.list_templates():
        table.add_row(t["name"], t["method"], t["description"])

    console.print(table)


if __name__ == "__main__":
    cli()
