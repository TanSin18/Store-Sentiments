"""
Word cloud and text visualization module.

This module provides functionality for creating word clouds,
frequency analysis, and other text visualizations.
"""

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from loguru import logger
from wordcloud import WordCloud

from store_sentiments.config import get_config
from store_sentiments.utils.text_processing import clean_text, get_ngrams, tokenize_text


def create_wordcloud(
    text: Union[str, List[str]],
    output_path: Optional[Union[str, Path]] = None,
    title: str = "Word Cloud",
    **kwargs,
) -> WordCloud:
    """
    Create a word cloud from text.

    Args:
        text: Input text or list of texts
        output_path: Path to save the word cloud image
        title: Title for the plot
        **kwargs: Additional arguments for WordCloud

    Returns:
        WordCloud object
    """
    config = get_config()

    # Combine text if list provided
    if isinstance(text, list):
        text = " ".join(text)

    # Get default wordcloud config
    wc_config = config.visualization.wordcloud
    wordcloud_kwargs = {
        "width": wc_config.width,
        "height": wc_config.height,
        "background_color": wc_config.background_color,
        "max_words": wc_config.max_words,
        "colormap": wc_config.colormap,
    }

    # Update with user-provided kwargs
    wordcloud_kwargs.update(kwargs)

    # Generate word cloud
    logger.info("Generating word cloud...")
    wordcloud = WordCloud(**wordcloud_kwargs).generate(text)

    # Create plot
    plt.figure(figsize=(16, 8), dpi=config.visualization.figure_dpi)
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title(title, fontsize=20, fontweight="bold", pad=20)
    plt.tight_layout()

    # Save if output path provided
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, bbox_inches="tight", dpi=config.visualization.figure_dpi)
        logger.info(f"Word cloud saved to {output_path}")

    return wordcloud


def create_sentiment_wordclouds(
    df: pd.DataFrame,
    text_column: str,
    sentiment_column: str,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, WordCloud]:
    """
    Create separate word clouds for each sentiment category.

    Args:
        df: DataFrame containing text and sentiment
        text_column: Name of text column
        sentiment_column: Name of sentiment column
        output_dir: Directory to save word clouds

    Returns:
        Dictionary mapping sentiment labels to WordCloud objects
    """
    wordclouds = {}

    for sentiment in df[sentiment_column].unique():
        # Filter by sentiment
        sentiment_df = df[df[sentiment_column] == sentiment]
        texts = sentiment_df[text_column].tolist()

        # Create word cloud
        output_path = None
        if output_dir:
            output_dir = Path(output_dir)
            output_path = output_dir / f"wordcloud_{sentiment.lower()}.png"

        wc = create_wordcloud(
            texts,
            output_path=output_path,
            title=f"{sentiment} Reviews Word Cloud",
        )
        wordclouds[sentiment] = wc

    return wordclouds


def calculate_word_frequencies(
    texts: Union[str, List[str]],
    top_n: int = 20,
    remove_stopwords: bool = True,
) -> Counter:
    """
    Calculate word frequencies from texts.

    Args:
        texts: Input text or list of texts
        top_n: Number of top words to return
        remove_stopwords: Whether to remove stopwords

    Returns:
        Counter object with word frequencies
    """
    # Combine texts
    if isinstance(texts, list):
        texts = " ".join(texts)

    # Clean text
    cleaned_text = clean_text(
        texts,
        remove_stopwords_flag=remove_stopwords,
    )

    # Tokenize
    tokens = tokenize_text(cleaned_text)

    # Calculate frequencies
    freq = Counter(tokens)

    logger.info(f"Calculated frequencies for {len(freq)} unique words")
    return freq


def calculate_ngram_frequencies(
    texts: Union[str, List[str]],
    n: int = 2,
    top_n: int = 20,
    remove_stopwords: bool = True,
) -> Counter:
    """
    Calculate n-gram frequencies from texts.

    Args:
        texts: Input text or list of texts
        n: N-gram size
        top_n: Number of top n-grams to return
        remove_stopwords: Whether to remove stopwords

    Returns:
        Counter object with n-gram frequencies
    """
    # Combine texts
    if isinstance(texts, list):
        texts = " ".join(texts)

    # Clean text
    cleaned_text = clean_text(
        texts,
        remove_stopwords_flag=remove_stopwords,
    )

    # Tokenize
    tokens = tokenize_text(cleaned_text)

    # Get n-grams
    ngrams = get_ngrams(tokens, n)

    # Calculate frequencies
    freq = Counter(ngrams)

    logger.info(f"Calculated frequencies for {len(freq)} unique {n}-grams")
    return freq


def plot_word_frequencies(
    freq: Counter,
    top_n: int = 20,
    title: str = "Top Word Frequencies",
    output_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    Plot word frequency bar chart.

    Args:
        freq: Counter object with word frequencies
        top_n: Number of top words to plot
        title: Title for the plot
        output_path: Path to save the plot
    """
    config = get_config()

    # Get top N words
    top_words = freq.most_common(top_n)
    words, counts = zip(*top_words)

    # Create plot
    plt.figure(figsize=(12, 8), dpi=config.visualization.figure_dpi)
    plt.barh(range(len(words)), counts, color="steelblue")
    plt.yticks(range(len(words)), words)
    plt.xlabel("Frequency", fontsize=12)
    plt.ylabel("Words", fontsize=12)
    plt.title(title, fontsize=16, fontweight="bold")
    plt.gca().invert_yaxis()  # Highest at top
    plt.tight_layout()

    # Save if output path provided
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, bbox_inches="tight", dpi=config.visualization.figure_dpi)
        logger.info(f"Frequency plot saved to {output_path}")

    plt.show()


def plot_ngram_frequencies(
    freq: Counter,
    top_n: int = 20,
    n: int = 2,
    title: Optional[str] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    Plot n-gram frequency bar chart.

    Args:
        freq: Counter object with n-gram frequencies
        top_n: Number of top n-grams to plot
        n: N-gram size (for title)
        title: Title for the plot
        output_path: Path to save the plot
    """
    if title is None:
        title = f"Top {n}-gram Frequencies"

    # Get top N n-grams
    top_ngrams = freq.most_common(top_n)
    ngrams, counts = zip(*top_ngrams)

    # Convert tuples to strings
    ngram_strings = [" ".join(ng) for ng in ngrams]

    # Create plot
    config = get_config()
    plt.figure(figsize=(12, 8), dpi=config.visualization.figure_dpi)
    plt.barh(range(len(ngram_strings)), counts, color="coral")
    plt.yticks(range(len(ngram_strings)), ngram_strings)
    plt.xlabel("Frequency", fontsize=12)
    plt.ylabel(f"{n}-grams", fontsize=12)
    plt.title(title, fontsize=16, fontweight="bold")
    plt.gca().invert_yaxis()
    plt.tight_layout()

    # Save if output path provided
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, bbox_inches="tight", dpi=config.visualization.figure_dpi)
        logger.info(f"N-gram frequency plot saved to {output_path}")

    plt.show()


def plot_sentiment_distribution(
    df: pd.DataFrame,
    sentiment_column: str = "sentiment",
    output_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    Plot sentiment distribution.

    Args:
        df: DataFrame with sentiment column
        sentiment_column: Name of sentiment column
        output_path: Path to save the plot
    """
    config = get_config()

    # Count sentiments
    sentiment_counts = df[sentiment_column].value_counts()

    # Create plot
    plt.figure(figsize=(10, 6), dpi=config.visualization.figure_dpi)

    # Create bar plot
    colors = {"Positive": "green", "Negative": "red", "Neutral": "gray"}
    sentiment_colors = [colors.get(s, "blue") for s in sentiment_counts.index]

    plt.bar(sentiment_counts.index, sentiment_counts.values, color=sentiment_colors)
    plt.xlabel("Sentiment", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.title("Sentiment Distribution", fontsize=16, fontweight="bold")

    # Add count labels on bars
    for i, (sentiment, count) in enumerate(sentiment_counts.items()):
        plt.text(i, count, str(count), ha="center", va="bottom", fontsize=10)

    plt.tight_layout()

    # Save if output path provided
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, bbox_inches="tight", dpi=config.visualization.figure_dpi)
        logger.info(f"Sentiment distribution plot saved to {output_path}")

    plt.show()


def plot_polarity_histogram(
    df: pd.DataFrame,
    polarity_column: str = "polarity",
    output_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    Plot histogram of polarity scores.

    Args:
        df: DataFrame with polarity column
        polarity_column: Name of polarity column
        output_path: Path to save the plot
    """
    config = get_config()

    plt.figure(figsize=(10, 6), dpi=config.visualization.figure_dpi)

    plt.hist(df[polarity_column], bins=50, color="steelblue", edgecolor="black", alpha=0.7)
    plt.xlabel("Polarity Score", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.title("Distribution of Polarity Scores", fontsize=16, fontweight="bold")
    plt.axvline(x=0, color="red", linestyle="--", linewidth=2, label="Neutral")
    plt.legend()
    plt.tight_layout()

    # Save if output path provided
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, bbox_inches="tight", dpi=config.visualization.figure_dpi)
        logger.info(f"Polarity histogram saved to {output_path}")

    plt.show()


def analyze_and_visualize_text(
    df: pd.DataFrame,
    text_column: str,
    sentiment_column: Optional[str] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, any]:
    """
    Comprehensive text analysis and visualization.

    Args:
        df: DataFrame with text data
        text_column: Name of text column
        sentiment_column: Name of sentiment column (optional)
        output_dir: Directory to save visualizations

    Returns:
        Dictionary with analysis results
    """
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    # Combine all texts
    all_texts = df[text_column].tolist()

    # Word frequencies
    logger.info("Calculating word frequencies...")
    word_freq = calculate_word_frequencies(all_texts)
    results["word_frequencies"] = word_freq

    # Plot word frequencies
    plot_word_frequencies(
        word_freq,
        output_path=output_dir / "word_frequencies.png" if output_dir else None,
    )

    # N-gram frequencies
    config = get_config()
    for n in range(
        config.text_processing.ngrams.min_n,
        config.text_processing.ngrams.max_n + 1,
    ):
        logger.info(f"Calculating {n}-gram frequencies...")
        ngram_freq = calculate_ngram_frequencies(all_texts, n=n)
        results[f"{n}gram_frequencies"] = ngram_freq

        # Plot
        plot_ngram_frequencies(
            ngram_freq,
            n=n,
            output_path=output_dir / f"{n}gram_frequencies.png" if output_dir else None,
        )

    # Word cloud
    logger.info("Creating word cloud...")
    create_wordcloud(
        all_texts,
        output_path=output_dir / "wordcloud_all.png" if output_dir else None,
        title="All Reviews Word Cloud",
    )

    # Sentiment-specific analysis
    if sentiment_column and sentiment_column in df.columns:
        logger.info("Creating sentiment-specific word clouds...")
        sentiment_wcs = create_sentiment_wordclouds(
            df,
            text_column,
            sentiment_column,
            output_dir=output_dir,
        )
        results["sentiment_wordclouds"] = sentiment_wcs

        # Plot sentiment distribution
        plot_sentiment_distribution(
            df,
            sentiment_column,
            output_path=output_dir / "sentiment_distribution.png" if output_dir else None,
        )

        # Plot polarity if available
        if "polarity" in df.columns:
            plot_polarity_histogram(
                df,
                output_path=output_dir / "polarity_histogram.png" if output_dir else None,
            )

    logger.info("Text analysis and visualization complete!")
    return results
