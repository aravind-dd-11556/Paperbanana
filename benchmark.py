#!/usr/bin/env python3
"""ATLAS Benchmark: ATLAS (pure ML/CV) vs VLM analyzer on the same image corpus.

Usage:
  python benchmark.py analyze --corpus ./test_images/ --output ./benchmark_results/
  python benchmark.py compare --ml-json atlas.json --vlm-json vlm.json
  python benchmark.py ssim --image a.png --reference b.png

Produces:
  - Per-image analysis JSON (analyze mode)
  - Summary statistics table (printed to console)
  - Comparison metrics (compare mode)
"""
import json
import time
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

console = Console()


@click.group()
def cli():
    """ATLAS Benchmark Suite — Algorithmic Textual Layout Analysis System."""


@cli.command()
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), required=True,
              help="Directory containing test images (.png, .jpg, .jpeg, .webp)")
@click.option("--output", type=click.Path(path_type=Path), default="./benchmark_results/",
              help="Output directory for results")
@click.option("--verbose", is_flag=True, help="Enable verbose logging")
def analyze(corpus: Path, output: Path, verbose: bool):
    """Run ATLAS analyzer on all images in corpus and report timing."""
    from paperbanana.agents.ml_image_analyzer import MLImageAnalyzerAgent
    from paperbanana.logging_setup import setup_logger

    if verbose:
        setup_logger("paperbanana", verbose=True)

    output.mkdir(parents=True, exist_ok=True)

    image_exts = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
    images = sorted(
        p for p in corpus.iterdir()
        if p.suffix.lower() in image_exts
    )

    if not images:
        console.print(f"[red]No images found in {corpus}[/red]")
        return

    console.print(f"Found [bold]{len(images)}[/bold] images in {corpus}\n")

    analyzer = MLImageAnalyzerAgent()
    results: list[dict] = []

    for img_path in images:
        console.print(f"  Analyzing [cyan]{img_path.name}[/cyan]...", end=" ")
        try:
            t0 = time.perf_counter()
            result = analyzer.run(img_path)
            elapsed = (time.perf_counter() - t0) * 1000

            # Save individual result
            out_file = output / f"bench_{img_path.stem}.json"
            out_file.write_text(json.dumps(result, indent=2, default=str))

            meta = result.get("metadata", {})
            results.append({
                "image": img_path.name,
                "type": result["diagram_type"],
                "confidence": result.get("type_confidence", 0),
                "elements": len(result.get("elements", [])),
                "connections": len(result.get("connections", [])),
                "text_fragments": len(result.get("text_content", [])),
                "techniques": len(meta.get("techniques_used", [])),
                "time_ms": elapsed,
                "symmetry": result.get("symmetry_info", "none"),
            })
            console.print(f"[green]{elapsed:.0f}ms[/green] | "
                          f"{result['diagram_type']} ({result.get('type_confidence', 0):.0%})")
        except Exception as e:
            console.print(f"[red]FAILED: {e}[/red]")
            results.append({"image": img_path.name, "error": str(e)})

    # Summary table
    console.print()
    table = Table(title="ATLAS Benchmark Results")
    table.add_column("Image", style="cyan")
    table.add_column("Type", style="green")
    table.add_column("Conf", justify="right")
    table.add_column("Elements", justify="right")
    table.add_column("Connections", justify="right")
    table.add_column("Text", justify="right")
    table.add_column("Techniques", justify="right")
    table.add_column("Time (ms)", justify="right", style="yellow")
    table.add_column("Symmetry")

    for r in results:
        if "error" in r:
            table.add_row(r["image"], "[red]ERROR[/red]", "", "", "", "", "", "", r.get("error", ""))
            continue
        table.add_row(
            r["image"],
            r["type"],
            f"{r['confidence']:.0%}",
            str(r["elements"]),
            str(r["connections"]),
            str(r["text_fragments"]),
            str(r["techniques"]),
            f"{r['time_ms']:.0f}",
            r["symmetry"] or "none",
        )

    console.print(table)

    # Aggregate stats
    valid = [r for r in results if "error" not in r]
    if valid:
        avg_time = sum(r["time_ms"] for r in valid) / len(valid)
        avg_elems = sum(r["elements"] for r in valid) / len(valid)
        avg_techs = sum(r["techniques"] for r in valid) / len(valid)
        console.print(f"\n[bold]Summary:[/bold] {len(valid)}/{len(results)} succeeded")
        console.print(f"  Avg time: {avg_time:.0f}ms | Avg elements: {avg_elems:.1f} | "
                      f"Avg techniques: {avg_techs:.1f}")


@cli.command()
@click.option("--ml-json", type=click.Path(exists=True, path_type=Path), required=True,
              help="ML analysis JSON file")
@click.option("--vlm-json", type=click.Path(exists=True, path_type=Path), required=True,
              help="VLM analysis JSON file")
def compare(ml_json: Path, vlm_json: Path):
    """Compare ATLAS output against VLM analyzer output."""
    from paperbanana.utils.image_comparison import compare_analysis_results

    ml_data = json.loads(ml_json.read_text())
    vlm_data = json.loads(vlm_json.read_text())

    metrics = compare_analysis_results(ml_data, vlm_data)

    console.print(f"\n[bold]Comparison: ATLAS vs VLM[/bold]")
    console.print(f"  ATLAS: {ml_json.name}")
    console.print(f"  VLM:   {vlm_json.name}\n")

    table = Table(title="Comparison Metrics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")

    for k, v in sorted(metrics.items()):
        if isinstance(v, float):
            table.add_row(k, f"{v:.3f}")
        else:
            table.add_row(k, str(v))

    console.print(table)

    # Overall score
    key_metrics = ["type_match", "element_count_ratio", "text_f1"]
    available = [metrics[k] for k in key_metrics if k in metrics]
    if available:
        overall = sum(available) / len(available)
        console.print(f"\n[bold]Overall similarity score: {overall:.1%}[/bold]")


@cli.command()
@click.option("--image", type=click.Path(exists=True, path_type=Path), required=True,
              help="Image to compare SSIM on")
@click.option("--reference", type=click.Path(exists=True, path_type=Path), required=True,
              help="Reference image for SSIM comparison")
def ssim(image: Path, reference: Path):
    """Compute SSIM between two images."""
    import cv2
    from paperbanana.utils.image_comparison import compare_images_ssim

    img1 = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(str(reference), cv2.IMREAD_GRAYSCALE)

    if img1 is None or img2 is None:
        console.print("[red]Could not read one or both images[/red]")
        return

    score, _ = compare_images_ssim(img1, img2)
    console.print(f"SSIM({image.name}, {reference.name}) = [bold green]{score:.4f}[/bold green]")


if __name__ == "__main__":
    cli()
