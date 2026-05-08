"""CLI: Ingest a financial report PDF into the vector store."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import typer
from rich.console import Console

from src.ingest import ingest_report

console = Console()
app = typer.Typer()


@app.command()
def ingest(
    pdf_path: str = typer.Argument(..., help="Path to the PDF file"),
    company: str = typer.Option(..., "--company", "-c", help="Company name"),
    fiscal_year: str = typer.Option(..., "--year", "-y", help="Fiscal year (e.g., FY2024)"),
    no_extract: bool = typer.Option(False, "--no-extract", help="Skip Gemini insight extraction"),
) -> None:
    """Ingest a financial report PDF into BigQuery for RAG queries."""
    console.print(f"\n[bold cyan]Ingesting:[/bold cyan] {pdf_path}")
    console.print(f"  Company: {company}")
    console.print(f"  Year:    {fiscal_year}\n")

    result = ingest_report(
        pdf_path=pdf_path,
        company=company,
        fiscal_year=fiscal_year,
        extract_insights=not no_extract,
    )

    if "error" in result:
        console.print(f"[red]Error:[/red] {result['error']}")
    else:
        console.print("\n[bold green]Done![/bold green]")
        console.print(f"  Sections: {result['sections']}")
        console.print(f"  Embeddings: {result['embeddings']}")
        console.print(f"  Stored: {result['stored']}")


if __name__ == "__main__":
    app()
