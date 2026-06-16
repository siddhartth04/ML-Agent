"""
PdM Agent CLI entry point.

Commands:
  onboard    — onboard a new asset from a data file
  predict    — run on-demand prediction for an asset
  retrain    — queue and run a retrain job
  benchmark  — run C-MAPSS or CWRU benchmark
  framing    — show current framing decision for an asset
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(name="pdm-agent", help="Predictive Maintenance Agent — Kinesis platform")
console = Console()

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")


@app.command()
def onboard(
    machine_id: str = typer.Argument(..., help="Unique machine identifier"),
    data_file: Path = typer.Argument(..., help="Sensor data file (CSV or JSON)"),
    display_name: str = typer.Option("", help="Human-readable asset name"),
    customer_id: str = typer.Option("default"),
    auto_approve: bool = typer.Option(False, help="Auto-approve all checkpoints (for CI/testing)"),
) -> None:
    """Onboard a new asset: profile data, map tags→roles and asset→class, set framing."""
    from pdm_agent.ingestion.csv_reader import CsvReader
    from pdm_agent.ingestion.json_reader import JsonReader
    from pdm_agent.orchestration.agent import PdMAgent

    console.print(f"[bold]Onboarding asset:[/bold] {machine_id}")

    if data_file.suffix.lower() == ".csv":
        reader = CsvReader(default_machine_id=machine_id)
    else:
        reader = JsonReader(default_machine_id=machine_id)

    records = list(reader.read(data_file))
    console.print(f"  Loaded {len(records)} records from {data_file}")

    agent = PdMAgent(
        interactive_checkpoints=not auto_approve,
        auto_approve_checkpoints=auto_approve,
    )

    asset = agent.onboard_asset(
        machine_id=machine_id,
        display_name=display_name or machine_id,
        records=records,
        customer_id=customer_id,
    )

    console.print(f"[green]✓ Asset onboarded:[/green] {asset.asset_id}")
    console.print(f"  Equipment class: {asset.equipment_class}")
    console.print(f"  Framing: {agent.explain_framing(machine_id)}")


@app.command()
def predict(
    machine_id: str = typer.Argument(...),
    data_file: Path = typer.Argument(..., help="Recent sensor window (CSV or JSON)"),
    auto_approve: bool = typer.Option(False),
) -> None:
    """Run on-demand prediction for an already-onboarded asset."""
    from pdm_agent.ingestion.csv_reader import CsvReader
    from pdm_agent.ingestion.json_reader import JsonReader
    from pdm_agent.orchestration.agent import PdMAgent

    if data_file.suffix.lower() == ".csv":
        reader = CsvReader(default_machine_id=machine_id)
    else:
        reader = JsonReader(default_machine_id=machine_id)

    records = list(reader.read(data_file))

    agent = PdMAgent(
        interactive_checkpoints=not auto_approve,
        auto_approve_checkpoints=auto_approve,
    )

    prediction = agent.predict(machine_id=machine_id, records=records)
    _display_prediction(prediction)

    # Checkpoint (d): sign off before prediction becomes a maintenance action
    from pdm_agent.orchestration.checkpoints import CheckpointType, HumanCheckpoint
    ckpt = HumanCheckpoint(interactive=not auto_approve)
    result = ckpt.request(
        CheckpointType.prediction_to_action,
        payload={
            "machine_id": machine_id,
            "framing": prediction.framing.value,
            "value": prediction.prediction.value,
            "confidence": prediction.uncertainty.confidence,
            "recommendation": prediction.recommendation,
            "abstained": prediction.abstained,
        },
        auto_approve=auto_approve,
    )
    if result.approved:
        console.print("[green]✓ Prediction approved — ready to emit to Kinesis execution layer[/green]")
    else:
        console.print("[yellow]Prediction not approved by operator.[/yellow]")


@app.command()
def benchmark(
    dataset: str = typer.Argument("cwru", help="'cwru' or 'cmapss'"),
    data_dir: Path = typer.Option(Path("data"), help="Root data directory"),
) -> None:
    """Run end-to-end benchmark against public datasets (CWRU or C-MAPSS)."""
    if dataset.lower() == "cwru":
        from benchmarks.cwru import run_cwru_benchmark
        run_cwru_benchmark(data_dir=data_dir / "cwru")
    elif dataset.lower() == "cmapss":
        from benchmarks.cmapss import run_cmapss_benchmark
        run_cmapss_benchmark(data_dir=data_dir / "cmapss")
    else:
        console.print(f"[red]Unknown dataset: {dataset}. Choose 'cwru' or 'cmapss'.[/red]")
        raise typer.Exit(1)


@app.command()
def framing(
    machine_id: str = typer.Argument(...),
) -> None:
    """Show the current problem-framing decision for an asset."""
    from pdm_agent.orchestration.agent import PdMAgent
    agent = PdMAgent(interactive_checkpoints=False)
    explanation = agent.explain_framing(machine_id)
    console.print(f"[bold]{machine_id}[/bold] framing: {explanation}")


def _display_prediction(pred) -> None:
    """Pretty-print a PredictionObject to the console."""
    table = Table(title=f"Prediction: {pred.machine_id}")
    table.add_column("Field", style="bold")
    table.add_column("Value")

    table.add_row("Framing", pred.framing.value)
    table.add_row("Prediction type", pred.prediction.type.value)
    table.add_row("Value", f"{pred.prediction.value:.4f}")
    table.add_row(
        "Interval",
        f"[{pred.prediction.interval.low:.4f}, {pred.prediction.interval.high:.4f}] "
        f"@ {pred.prediction.interval.confidence:.0%}",
    )
    table.add_row("Confidence", f"{pred.uncertainty.confidence:.2f}")
    table.add_row("Abstained", str(pred.abstained))
    if pred.abstain_reason:
        table.add_row("Abstain reason", pred.abstain_reason)
    table.add_row(
        "Data quality",
        f"coverage={pred.data_quality.window_coverage:.0%}  "
        f"stale={pred.data_quality.stale}  gaps={pred.data_quality.gaps_detected}",
    )
    table.add_row("Equipment class", pred.equipment_class)
    table.add_row("Current level", pred.graduation.current_level)
    if pred.graduation.next_level_unlocks_when:
        table.add_row("Next level unlocks when", pred.graduation.next_level_unlocks_when)

    console.print(table)

    if pred.physics_findings:
        console.print("\n[bold]Physics Findings:[/bold]")
        for f in pred.physics_findings:
            console.print(f"  [{f.severity.value.upper()}] {f.fault_mode}: {f.evidence}")

    if pred.recommendation:
        console.print(f"\n[bold]Recommendation:[/bold]\n{pred.recommendation}")


if __name__ == "__main__":
    app()
