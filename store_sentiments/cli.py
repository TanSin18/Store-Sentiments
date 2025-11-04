"""
Command-line interface for Store Sentiments application.

This module provides a CLI for running sentiment analysis workflows.
"""

from pathlib import Path
from typing import Optional

import click
import pandas as pd
from loguru import logger
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from store_sentiments.analysis.sentiment import analyze_dataframe, get_sentiment_analyzer
from store_sentiments.config import get_config, reset_config
from store_sentiments.scrapers.google_reviews import scrape_store_reviews
from store_sentiments.utils.data_handler import load_csv, save_csv
from store_sentiments.utils.logger import setup_logger
from store_sentiments.visualization.wordcloud_viz import analyze_and_visualize_text

console = Console()


@click.group()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    help="Path to configuration file",
)
@click.option(
    "--log-level",
    "-l",
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]),
    default="INFO",
    help="Logging level",
)
def cli(config: Optional[str], log_level: str):
    """Store Sentiments - Advanced sentiment analysis for retail reviews."""
    # Reset config if custom config provided
    if config:
        reset_config()

    # Setup logging
    setup_logger(level=log_level)

    # Initialize config
    get_config()

    console.print("[bold blue]Store Sentiments[/bold blue] - Ready!", style="bold")


@cli.command()
@click.option(
    "--url",
    "-u",
    required=True,
    help="Google Maps URL of the store",
)
@click.option(
    "--name",
    "-n",
    required=True,
    help="Name of the store",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    help="Output CSV file path",
)
@click.option(
    "--max-reviews",
    "-m",
    type=int,
    help="Maximum number of reviews to scrape",
)
@click.option(
    "--headless/--no-headless",
    default=True,
    help="Run browser in headless mode",
)
def scrape(
    url: str,
    name: str,
    output: Optional[str],
    max_reviews: Optional[int],
    headless: bool,
):
    """Scrape reviews from Google Maps."""
    console.print(f"\n[bold]Scraping reviews for:[/bold] {name}")
    console.print(f"[dim]URL:[/dim] {url}\n")

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Scraping reviews...", total=None)

            # Scrape reviews
            reviews = scrape_store_reviews(
                store_url=url,
                store_name=name,
                max_reviews=max_reviews,
                headless=headless,
            )

            progress.update(task, completed=True)

        if not reviews:
            console.print("[yellow]No reviews found![/yellow]")
            return

        # Convert to DataFrame
        df = pd.DataFrame([vars(r) for r in reviews])

        # Display summary
        console.print(f"\n[green]✓[/green] Successfully scraped [bold]{len(reviews)}[/bold] reviews")

        # Show preview
        table = Table(title="Review Preview (First 5)")
        table.add_column("Reviewer", style="cyan")
        table.add_column("Rating", style="yellow")
        table.add_column("Review Text", style="white", overflow="fold")

        for _, row in df.head().iterrows():
            table.add_row(
                row["reviewer_name"],
                str(row["rating"]),
                row["review_text"][:100] + "..." if len(row["review_text"]) > 100 else row["review_text"],
            )

        console.print(table)

        # Save to file
        if output:
            output_path = Path(output)
        else:
            config = get_config()
            output_path = config.paths.raw_data_dir / f"{name.replace(' ', '_')}_reviews.csv"

        save_csv(df, output_path)
        console.print(f"\n[green]✓[/green] Reviews saved to: [bold]{output_path}[/bold]")

    except Exception as e:
        console.print(f"[red]✗[/red] Error: {e}")
        logger.exception("Error during scraping")
        raise click.Abort()


@cli.command()
@click.option(
    "--input",
    "-i",
    "input_file",
    required=True,
    type=click.Path(exists=True),
    help="Input CSV file with reviews",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    help="Output CSV file path",
)
@click.option(
    "--text-column",
    "-t",
    default="review_text",
    help="Name of the text column",
)
@click.option(
    "--rating-column",
    "-r",
    default="rating",
    help="Name of the rating column",
)
@click.option(
    "--model",
    "-m",
    type=click.Choice(["transformers", "textblob", "vader", "ensemble"]),
    help="Sentiment analysis model to use",
)
def analyze(
    input_file: str,
    output: Optional[str],
    text_column: str,
    rating_column: str,
    model: Optional[str],
):
    """Analyze sentiment of reviews."""
    console.print(f"\n[bold]Analyzing sentiment in:[/bold] {input_file}\n")

    try:
        # Load data
        with console.status("[bold blue]Loading data..."):
            df = load_csv(input_file)

        console.print(f"[green]✓[/green] Loaded [bold]{len(df)}[/bold] reviews")

        # Validate columns
        if text_column not in df.columns:
            console.print(f"[red]✗[/red] Column '{text_column}' not found in data")
            raise click.Abort()

        # Analyze sentiment
        console.print(f"\n[bold]Running sentiment analysis...[/bold]")
        console.print(f"[dim]Model: {model or 'default (from config)'}[/dim]\n")

        df = analyze_dataframe(
            df,
            text_column=text_column,
            rating_column=rating_column if rating_column in df.columns else None,
            analyzer_type=model,
        )

        # Display summary
        console.print(f"\n[green]✓[/green] Analysis complete!")

        # Show sentiment distribution
        sentiment_counts = df["sentiment"].value_counts()
        table = Table(title="Sentiment Distribution")
        table.add_column("Sentiment", style="cyan")
        table.add_column("Count", style="yellow")
        table.add_column("Percentage", style="green")

        for sentiment, count in sentiment_counts.items():
            percentage = (count / len(df)) * 100
            table.add_row(sentiment, str(count), f"{percentage:.1f}%")

        console.print(table)

        # Show statistics
        console.print(f"\n[bold]Polarity Statistics:[/bold]")
        console.print(f"  Mean: {df['polarity'].mean():.3f}")
        console.print(f"  Std:  {df['polarity'].std():.3f}")
        console.print(f"  Min:  {df['polarity'].min():.3f}")
        console.print(f"  Max:  {df['polarity'].max():.3f}")

        # Save results
        if output:
            output_path = Path(output)
        else:
            config = get_config()
            input_name = Path(input_file).stem
            output_path = config.paths.processed_data_dir / f"{input_name}_analyzed.csv"

        save_csv(df, output_path)
        console.print(f"\n[green]✓[/green] Results saved to: [bold]{output_path}[/bold]")

    except Exception as e:
        console.print(f"[red]✗[/red] Error: {e}")
        logger.exception("Error during analysis")
        raise click.Abort()


@cli.command()
@click.option(
    "--input",
    "-i",
    "input_file",
    required=True,
    type=click.Path(exists=True),
    help="Input CSV file with analyzed reviews",
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(),
    help="Output directory for visualizations",
)
@click.option(
    "--text-column",
    "-t",
    default="review_text",
    help="Name of the text column",
)
@click.option(
    "--sentiment-column",
    "-s",
    default="sentiment",
    help="Name of the sentiment column",
)
def visualize(
    input_file: str,
    output_dir: Optional[str],
    text_column: str,
    sentiment_column: str,
):
    """Create visualizations from analyzed reviews."""
    console.print(f"\n[bold]Creating visualizations for:[/bold] {input_file}\n")

    try:
        # Load data
        with console.status("[bold blue]Loading data..."):
            df = load_csv(input_file)

        console.print(f"[green]✓[/green] Loaded [bold]{len(df)}[/bold] reviews")

        # Set output directory
        if output_dir:
            output_path = Path(output_dir)
        else:
            config = get_config()
            input_name = Path(input_file).stem
            output_path = config.paths.output_dir / input_name / "visualizations"

        output_path.mkdir(parents=True, exist_ok=True)

        # Create visualizations
        console.print(f"\n[bold]Generating visualizations...[/bold]\n")

        with console.status("[bold blue]Creating word clouds and frequency plots..."):
            results = analyze_and_visualize_text(
                df,
                text_column=text_column,
                sentiment_column=sentiment_column if sentiment_column in df.columns else None,
                output_dir=output_path,
            )

        console.print(f"\n[green]✓[/green] Visualizations created!")
        console.print(f"\n[green]✓[/green] Saved to: [bold]{output_path}[/bold]")

        # List generated files
        viz_files = list(output_path.glob("*.png"))
        if viz_files:
            console.print(f"\n[bold]Generated files:[/bold]")
            for file in viz_files:
                console.print(f"  • {file.name}")

    except Exception as e:
        console.print(f"[red]✗[/red] Error: {e}")
        logger.exception("Error during visualization")
        raise click.Abort()


@cli.command()
@click.option(
    "--url",
    "-u",
    required=True,
    help="Google Maps URL of the store",
)
@click.option(
    "--name",
    "-n",
    required=True,
    help="Name of the store",
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(),
    help="Output directory for all results",
)
@click.option(
    "--model",
    "-m",
    type=click.Choice(["transformers", "textblob", "vader", "ensemble"]),
    help="Sentiment analysis model to use",
)
@click.option(
    "--max-reviews",
    type=int,
    help="Maximum number of reviews to scrape",
)
def pipeline(
    url: str,
    name: str,
    output_dir: Optional[str],
    model: Optional[str],
    max_reviews: Optional[int],
):
    """Run complete pipeline: scrape -> analyze -> visualize."""
    console.print(f"\n[bold blue]Running complete pipeline for:[/bold blue] {name}\n")

    try:
        config = get_config()

        # Set output directory
        if output_dir:
            base_output = Path(output_dir)
        else:
            base_output = config.paths.output_dir / name.replace(" ", "_")

        base_output.mkdir(parents=True, exist_ok=True)

        # Step 1: Scrape
        console.print("[bold]Step 1/3: Scraping reviews[/bold]")
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Scraping...", total=None)
            reviews = scrape_store_reviews(url, name, max_reviews, headless=True)
            progress.update(task, completed=True)

        if not reviews:
            console.print("[yellow]No reviews found![/yellow]")
            return

        df = pd.DataFrame([vars(r) for r in reviews])
        raw_file = base_output / "raw_reviews.csv"
        save_csv(df, raw_file)
        console.print(f"[green]✓[/green] Scraped {len(reviews)} reviews")

        # Step 2: Analyze
        console.print(f"\n[bold]Step 2/3: Analyzing sentiment[/bold]")
        df = analyze_dataframe(df, "review_text", "rating", analyzer_type=model)
        analyzed_file = base_output / "analyzed_reviews.csv"
        save_csv(df, analyzed_file)

        sentiment_counts = df["sentiment"].value_counts()
        for sentiment, count in sentiment_counts.items():
            console.print(f"  {sentiment}: {count}")

        console.print(f"[green]✓[/green] Analysis complete")

        # Step 3: Visualize
        console.print(f"\n[bold]Step 3/3: Creating visualizations[/bold]")
        viz_dir = base_output / "visualizations"
        analyze_and_visualize_text(df, "review_text", "sentiment", output_dir=viz_dir)
        console.print(f"[green]✓[/green] Visualizations created")

        # Summary
        console.print(f"\n[bold green]✓ Pipeline complete![/bold green]")
        console.print(f"\n[bold]Results saved to:[/bold] {base_output}")
        console.print(f"  • Raw data: raw_reviews.csv")
        console.print(f"  • Analyzed data: analyzed_reviews.csv")
        console.print(f"  • Visualizations: visualizations/")

    except Exception as e:
        console.print(f"[red]✗[/red] Pipeline failed: {e}")
        logger.exception("Error during pipeline execution")
        raise click.Abort()


def main():
    """Main entry point."""
    cli()


if __name__ == "__main__":
    main()
