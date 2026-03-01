#!/usr/bin/env python3
"""PaperBanana CLI — Automated Academic Illustration Generator.

Implements the 5-agent pipeline from:
  PaperBanana: Automating Academic Illustration for AI Scientists
  arXiv:2601.23265

Usage examples:
  # Research diagram mode
  python main.py --text "We propose a two-stage pipeline..."
  python main.py --input paper.pdf --refs ./references/

  # NEET Biology mode
  python main.py --mode neet --text "Draw and label the structure of a nephron"
  python main.py --mode neet --text "Show the stages of mitosis" --questions 8

  # Analyze mode — extract textual representation from an image (AI/VLM)
  python main.py --mode analyze --input diagram.png
  python main.py --mode analyze --input chart.jpg --output ./outputs/

  # ATLAS mode — extract textual representation using pure ML/CV (no AI)
  python main.py --mode mlanalyse --input diagram.png
  python main.py --mode mlanalyse --input chart.jpg --verbose
"""
import json
import sys
from pathlib import Path

import click
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from paperbanana.logging_setup import setup_logger
from paperbanana.neet_pipeline import NEETPipeline
from paperbanana.pipeline import Pipeline
from paperbanana.utils.pdf_reader import (
    extract_methodology_section,
    extract_text_from_pdf,
)

console = Console()


def resolve_text(input_file, raw_text, is_neet: bool) -> str:
    if raw_text:
        console.print(f"[dim]Using text input ({len(raw_text)} chars)[/dim]")
        return raw_text
    if input_file:
        suffix = input_file.suffix.lower()
        if suffix == ".pdf":
            try:
                console.print(f"[dim]Extracting text from PDF: {input_file}[/dim]")
                full_text = extract_text_from_pdf(input_file)
                if is_neet:
                    return full_text[:6000]
                source_text = extract_methodology_section(full_text)
                console.print(
                    f"[dim]Extracted ~{len(source_text)} chars (methodology)[/dim]"
                )
                return source_text
            except ValueError as e:
                console.print(f"[bold red]PDF Error:[/bold red] {e}")
                sys.exit(1)
        elif suffix in (".txt", ".md"):
            text = input_file.read_text(encoding="utf-8")
            console.print(f"[dim]Loaded: {input_file} ({len(text)} chars)[/dim]")
            return text
        else:
            console.print(
                f"[bold red]Unsupported file type:[/bold red] {suffix}. Use .pdf or .txt"
            )
            sys.exit(1)
    console.print(
        "[bold red]Error:[/bold red] Provide --input <file> or --text <string>"
    )
    sys.exit(1)


@click.command()
@click.option(
    "--mode", "-m",
    type=click.Choice(["research", "neet", "analyze", "mlanalyse"]),
    default="research",
    show_default=True,
    help="Pipeline mode: 'research' | 'neet' | 'analyze' (AI) | 'mlanalyse' (ML, no AI).",
)
@click.option(
    "--input", "-i", "input_file",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to a PDF or .txt file.",
)
@click.option(
    "--text", "-t", "raw_text",
    type=str,
    default=None,
    help="Raw text / question string.",
)
@click.option(
    "--refs", "-r", "refs_folder",
    type=click.Path(path_type=Path),
    default=None,
    help="[research mode] Folder of reference images (optional).",
)
@click.option(
    "--output", "-o", "output_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory (default: ./outputs/).",
)
@click.option(
    "--config", "-c", "config_path",
    type=click.Path(exists=True),
    default="config.yaml",
    show_default=True,
    help="Path to config.yaml.",
)
@click.option(
    "--diagram-type",
    type=click.Choice(["auto", "methodology", "statistical"]),
    default="auto",
    show_default=True,
    help="[research mode] Force diagram type.",
)
@click.option(
    "--questions", "-q", "num_questions",
    type=int,
    default=5,
    show_default=True,
    help="[neet mode] Number of MCQ questions to generate.",
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    help="Enable debug-level logging.",
)
@click.option(
    "--pdf",
    is_flag=True,
    default=False,
    help="[neet mode] Export questions + diagram as a PDF after generation.",
)
def main(
    mode, input_file, raw_text, refs_folder, output_dir,
    config_path, diagram_type, num_questions, verbose, pdf
):
    """PaperBanana: Academic diagram generator. Use --mode neet for NEET Biology."""
    setup_logger("paperbanana", verbose=verbose)

    if mode in ("analyze", "mlanalyse"):
        if not input_file:
            console.print(
                f"[bold red]Error:[/bold red] --mode {mode} requires --input <image_file>"
            )
            sys.exit(1)
        if mode == "mlanalyse":
            _run_mlanalyse(input_file, output_dir, verbose)
        else:
            _run_analyze(input_file, output_dir, config_path, verbose)
        return

    source_text = resolve_text(input_file, raw_text, is_neet=(mode == "neet"))

    if mode == "neet":
        _run_neet(source_text, output_dir, config_path, num_questions, verbose, pdf)
    else:
        _run_research(
            source_text, refs_folder, output_dir,
            config_path, diagram_type, verbose
        )


def _run_neet(source_text, output_dir, config_path, num_questions, verbose, export_pdf=False):
    console.print(
        Panel(
            "[bold green]PaperBanana NEET Mode[/bold green]  |  "
            "Biology Diagram + MCQ Generator",
            expand=False,
        )
    )
    try:
        pipeline = NEETPipeline(config_path=config_path, num_questions=num_questions)
        result = pipeline.run(
            question_text=source_text,
            output_dir=output_dir,
        )

        pdf_line = ""
        if export_pdf:
            from paperbanana.utils.pdf_generator import generate_neet_pdf  # noqa: PLC0415
            pdf_path = generate_neet_pdf(
                questions_json=result.questions_json_path,
                diagram_image=result.diagram_path,
            )
            pdf_line = f"\n[bold]PDF:[/bold]       [magenta]{pdf_path}[/magenta]"
            console.print(f"\n[bold green]PDF saved:[/bold green] [magenta]{pdf_path}[/magenta]")

        # Print diagram path
        console.print(
            Panel(
                f"[bold green]Done![/bold green]\n"
                f"[bold]Topic:[/bold] {result.topic}\n"
                f"[bold]Diagram:[/bold] [cyan]{result.diagram_path}[/cyan]\n"
                f"[bold]Questions:[/bold] [cyan]{result.questions_json_path}[/cyan]"
                + pdf_line,
                expand=False,
            )
        )
        # Print MCQ table
        _print_mcq_table(result.questions)

    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user.[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"[bold red]NEET Pipeline failed:[/bold red] {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


def _run_analyze(input_file, output_dir, config_path, verbose):
    from paperbanana.utils.image_utils import SUPPORTED_EXTENSIONS  # noqa: PLC0415

    console.print(
        Panel(
            "[bold magenta]PaperBanana Analyze Mode[/bold magenta]  |  "
            "Image → Textual Representation",
            expand=False,
        )
    )

    suffix = input_file.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        console.print(
            f"[bold red]Unsupported image type:[/bold red] {suffix}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
        sys.exit(1)

    try:
        from paperbanana.agents.image_analyzer import ImageAnalyzerAgent  # noqa: PLC0415
        from paperbanana.utils.config_loader import load_config  # noqa: PLC0415

        config = load_config(config_path)
        client = __import__("ollama").Client(host=config["ollama"]["host"])
        analyzer = ImageAnalyzerAgent(
            client=client,
            model=config["ollama"]["vision_model"],
        )
        analysis = analyzer.run(input_file)

        # Save JSON output
        output_dir = output_dir or Path(config["pipeline"]["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)

        from datetime import datetime  # noqa: PLC0415
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = output_dir / f"analysis_{timestamp}.json"
        json_path.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")

        # Display results
        console.print(
            Panel(
                f"[bold green]Analysis Complete![/bold green]\n"
                f"[bold]Type:[/bold]     {analysis.diagram_type}\n"
                f"[bold]Title:[/bold]    {analysis.title}\n"
                f"[bold]Layout:[/bold]   {analysis.layout}\n"
                f"[bold]Elements:[/bold] {len(analysis.elements)}\n"
                f"[bold]Connections:[/bold] {len(analysis.connections)}\n"
                f"[bold]Colors:[/bold]   {', '.join(analysis.color_palette[:6])}\n"
                f"[bold]Saved:[/bold]    [cyan]{json_path}[/cyan]",
                expand=False,
            )
        )

        # Print textual representation
        console.print("\n[bold]Full Textual Representation:[/bold]\n")
        console.print(Panel(analysis.full_textual_representation, expand=True))

        # Print elements table
        if analysis.elements:
            table = Table(title="Detected Elements", show_lines=True)
            table.add_column("#", style="dim", width=4)
            table.add_column("Name", style="bold")
            table.add_column("Shape")
            table.add_column("Position")
            table.add_column("Color")
            for i, elem in enumerate(analysis.elements, 1):
                table.add_row(
                    str(i), elem.name, elem.shape, elem.position, elem.color
                )
            console.print(table)

        # Print connections
        if analysis.connections:
            console.print("\n[bold]Connections:[/bold]")
            for conn in analysis.connections:
                console.print(f"  → {conn}")

        # Print all text found in image
        if analysis.text_content:
            console.print("\n[bold]Text Content (reading order):[/bold]")
            for txt in analysis.text_content:
                console.print(f"  • {txt}")

    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user.[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"[bold red]Analyze failed:[/bold red] {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


def _run_mlanalyse(input_file, output_dir, verbose):
    from paperbanana.utils.image_utils import SUPPORTED_EXTENSIONS  # noqa: PLC0415

    console.print(
        Panel(
            "[bold yellow]ATLAS[/bold yellow]  |  "
            "Algorithmic Textual Layout Analysis System (pure ML/CV)",
            expand=False,
        )
    )

    suffix = input_file.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        console.print(
            f"[bold red]Unsupported image type:[/bold red] {suffix}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
        sys.exit(1)

    try:
        from paperbanana.agents.ml_image_analyzer import MLImageAnalyzerAgent  # noqa: PLC0415
        from paperbanana.models.schemas import ImageAnalysis  # noqa: PLC0415

        analyzer = MLImageAnalyzerAgent()
        result = analyzer.run(input_file)

        from paperbanana.models.schemas import (  # noqa: PLC0415
            AnalysisMetadata, ColorCoherenceInfo, TextureRegion,
        )

        # Build metadata if available
        meta_raw = result.get("metadata")
        metadata = None
        if meta_raw:
            metadata = AnalysisMetadata(**meta_raw)

        # Build CCV info
        ccv_list = [ColorCoherenceInfo(**c) for c in result.get("color_coherence", [])]

        # Build texture regions
        tex_list = [TextureRegion(**t) for t in result.get("texture_regions", [])]

        # Build the same Pydantic model for consistency
        analysis = ImageAnalysis(
            diagram_type=result["diagram_type"],
            title=result["title"],
            layout=result["layout"],
            elements=result["elements"],
            connections=result["connections"],
            text_content=result["text_content"],
            color_palette=result["color_palette"],
            spatial_description=result["spatial_description"],
            full_textual_representation=result["full_textual_representation"],
            type_confidence=result.get("type_confidence", 0.0),
            color_coherence=ccv_list,
            texture_regions=tex_list,
            symmetry_info=result.get("symmetry_info", ""),
            metadata=metadata,
        )

        # Save JSON output
        output_dir = output_dir or Path("./outputs")
        output_dir.mkdir(parents=True, exist_ok=True)

        from datetime import datetime  # noqa: PLC0415
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = output_dir / f"mlanalysis_{timestamp}.json"
        json_path.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")

        # Display results
        method_desc = "OpenCV + KMeans + OCR (no AI/LLM)"
        if metadata and metadata.techniques_used:
            method_desc = " + ".join(metadata.techniques_used[:6])
        time_str = ""
        if metadata:
            time_str = f"\n[bold]Time:[/bold]    {metadata.processing_time_ms:.0f}ms"
        conf_str = ""
        if analysis.type_confidence > 0:
            conf_str = f" ({analysis.type_confidence:.0%})"
        sym_str = ""
        if analysis.symmetry_info:
            sym_str = f"\n[bold]Symmetry:[/bold] {analysis.symmetry_info}"

        console.print(
            Panel(
                f"[bold green]ATLAS Analysis Complete![/bold green]\n"
                f"[bold]Method:[/bold]  {method_desc}\n"
                f"[bold]Type:[/bold]    {analysis.diagram_type}{conf_str}\n"
                f"[bold]Title:[/bold]   {analysis.title}\n"
                f"[bold]Layout:[/bold]  {analysis.layout}\n"
                f"[bold]Elements:[/bold] {len(analysis.elements)}\n"
                f"[bold]Connections:[/bold] {len(analysis.connections)}\n"
                f"[bold]OCR texts:[/bold] {len(analysis.text_content)}\n"
                f"[bold]Colors:[/bold]  {', '.join(analysis.color_palette[:6])}"
                f"{sym_str}{time_str}\n"
                f"[bold]Saved:[/bold]   [cyan]{json_path}[/cyan]",
                expand=False,
            )
        )

        # Print full textual representation
        console.print("\n[bold]Full Textual Representation (ATLAS):[/bold]\n")
        console.print(Panel(analysis.full_textual_representation, expand=True))

        # Print elements table
        if analysis.elements:
            table = Table(title="Detected Elements (ATLAS)", show_lines=True)
            table.add_column("#", style="dim", width=4)
            table.add_column("Name", style="bold")
            table.add_column("Shape")
            table.add_column("Position")
            table.add_column("Color")
            table.add_column("Size")
            table.add_column("Conf", justify="right")
            table.add_column("Texture")
            for i, elem in enumerate(analysis.elements, 1):
                conf = f"{elem.confidence:.0%}" if elem.confidence > 0 else ""
                table.add_row(
                    str(i), elem.name, elem.shape,
                    elem.position, elem.color, elem.size,
                    conf, elem.texture_label,
                )
            console.print(table)

        # Print connections
        if analysis.connections:
            console.print("\n[bold]Inferred Connections (proximity):[/bold]")
            for conn in analysis.connections:
                console.print(f"  → {conn}")

        # Print OCR text
        if analysis.text_content:
            console.print("\n[bold]OCR Text Content:[/bold]")
            for txt in analysis.text_content:
                console.print(f"  • {txt}")

    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user.[/yellow]")
        sys.exit(1)
    except ImportError as e:
        console.print(
            f"[bold red]Missing ML dependency:[/bold red] {e}\n"
            "Install with: [cyan]pip install opencv-python-headless scikit-learn pytesseract[/cyan]"
        )
        sys.exit(1)
    except Exception as e:
        console.print(f"[bold red]ATLAS failed:[/bold red] {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


def _run_research(
    source_text, refs_folder, output_dir, config_path, diagram_type, verbose
):
    console.print(
        Panel(
            "[bold blue]PaperBanana[/bold blue]  |  "
            "Research Illustration Pipeline",
            expand=False,
        )
    )
    try:
        pipeline = Pipeline(config_path=config_path)
        output_path = pipeline.run(
            source_text=source_text,
            refs_folder=refs_folder,
            output_dir=output_dir,
            diagram_type=diagram_type,
        )
        console.print(
            Panel(
                f"[bold green]Done![/bold green]  Diagram saved to:\n"
                f"[cyan]{output_path}[/cyan]",
                expand=False,
            )
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user.[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"[bold red]Pipeline failed:[/bold red] {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


def _print_mcq_table(questions):
    if not questions:
        return
    console.print("\n[bold]Generated NEET MCQ Questions:[/bold]\n")
    for q in questions:
        table = Table(
            title=f"Q{q.question_number}. [{q.difficulty.upper()}] {q.question}",
            show_header=False,
            box=None,
            padding=(0, 2),
        )
        table.add_column("Option", style="bold")
        table.add_column("Text")
        for opt, text in [
            ("A", q.options.A), ("B", q.options.B),
            ("C", q.options.C), ("D", q.options.D)
        ]:
            style = "bold green" if opt == q.correct_answer else ""
            table.add_row(f"({opt})", text, style=style)
        console.print(table)
        console.print(
            f"  [dim]Answer: {q.correct_answer} | "
            f"NCERT: {q.ncert_reference}[/dim]"
        )
        console.print(f"  [dim italic]{q.explanation}[/dim italic]\n")


if __name__ == "__main__":
    main()
