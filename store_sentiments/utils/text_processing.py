"""
Text processing utilities for Store Sentiments application.

This module provides text cleaning, normalization, and preprocessing functions.
"""

import re
import string
from typing import List, Optional, Set

import nltk
from loguru import logger
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from store_sentiments.config import get_config

# Download required NLTK data
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    logger.info("Downloading NLTK punkt tokenizer...")
    nltk.download("punkt", quiet=True)

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    logger.info("Downloading NLTK stopwords...")
    nltk.download("stopwords", quiet=True)


def get_stopwords(language: str = "english") -> Set[str]:
    """
    Get stopwords for the specified language.

    Args:
        language: Language for stopwords (default: english)

    Returns:
        Set of stopwords
    """
    return set(stopwords.words(language))


def remove_html_artifacts(text: str) -> str:
    """
    Remove common HTML artifacts from text.

    Args:
        text: Input text

    Returns:
        Cleaned text
    """
    # Remove common HTML entities and artifacts
    artifacts = [
        r"&nbsp;",
        r"&amp;",
        r"&lt;",
        r"&gt;",
        r"&quot;",
        r"&#39;",
        r"<br>",
        r"<BR>",
    ]

    for artifact in artifacts:
        text = re.sub(artifact, " ", text, flags=re.IGNORECASE)

    # Remove any remaining HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    return text


def remove_urls(text: str) -> str:
    """
    Remove URLs from text.

    Args:
        text: Input text

    Returns:
        Text without URLs
    """
    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)
    return text


def remove_email_addresses(text: str) -> str:
    """
    Remove email addresses from text.

    Args:
        text: Input text

    Returns:
        Text without email addresses
    """
    text = re.sub(r"\S+@\S+", "", text)
    return text


def remove_special_characters(text: str, keep_punctuation: bool = False) -> str:
    """
    Remove special characters from text.

    Args:
        text: Input text
        keep_punctuation: If True, keep basic punctuation marks

    Returns:
        Cleaned text
    """
    if keep_punctuation:
        # Keep letters, numbers, and basic punctuation
        text = re.sub(r"[^a-zA-Z0-9\s.,!?;:'\"-]", " ", text)
    else:
        # Keep only letters, numbers, and spaces
        text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    return text


def remove_extra_whitespace(text: str) -> str:
    """
    Remove extra whitespace from text.

    Args:
        text: Input text

    Returns:
        Text with normalized whitespace
    """
    # Replace multiple spaces with single space
    text = re.sub(r"\s+", " ", text)
    # Remove leading/trailing whitespace
    text = text.strip()
    return text


def remove_stopwords_from_text(
    text: str,
    language: str = "english",
    custom_stopwords: Optional[Set[str]] = None,
) -> str:
    """
    Remove stopwords from text.

    Args:
        text: Input text
        language: Language for stopwords
        custom_stopwords: Additional custom stopwords to remove

    Returns:
        Text without stopwords
    """
    config = get_config()

    # Get stopwords
    stop_words = get_stopwords(language)
    if custom_stopwords:
        stop_words.update(custom_stopwords)

    # Tokenize and filter
    words = word_tokenize(text.lower())
    filtered_words = [
        word
        for word in words
        if word not in stop_words
        and len(word) >= config.text_processing.min_word_length
        and len(word) <= config.text_processing.max_word_length
    ]

    return " ".join(filtered_words)


def clean_text(
    text: str,
    remove_html: bool = True,
    remove_urls_flag: bool = True,
    remove_emails: bool = True,
    remove_special_chars: bool = True,
    remove_stopwords_flag: bool = False,
    lowercase: bool = True,
    keep_punctuation: bool = False,
) -> str:
    """
    Comprehensive text cleaning pipeline.

    Args:
        text: Input text
        remove_html: Remove HTML artifacts
        remove_urls_flag: Remove URLs
        remove_emails: Remove email addresses
        remove_special_chars: Remove special characters
        remove_stopwords_flag: Remove stopwords
        lowercase: Convert to lowercase
        keep_punctuation: Keep punctuation marks

    Returns:
        Cleaned text
    """
    if not isinstance(text, str):
        return ""

    # HTML artifacts
    if remove_html:
        text = remove_html_artifacts(text)

    # URLs
    if remove_urls_flag:
        text = remove_urls(text)

    # Email addresses
    if remove_emails:
        text = remove_email_addresses(text)

    # Special characters
    if remove_special_chars:
        text = remove_special_characters(text, keep_punctuation=keep_punctuation)

    # Lowercase
    if lowercase:
        text = text.lower()

    # Extra whitespace
    text = remove_extra_whitespace(text)

    # Stopwords (do this last to work with cleaned text)
    if remove_stopwords_flag:
        text = remove_stopwords_from_text(text)
        text = remove_extra_whitespace(text)  # Clean up whitespace again

    return text


def tokenize_text(text: str) -> List[str]:
    """
    Tokenize text into words.

    Args:
        text: Input text

    Returns:
        List of tokens
    """
    return word_tokenize(text)


def get_ngrams(tokens: List[str], n: int) -> List[tuple]:
    """
    Generate n-grams from tokens.

    Args:
        tokens: List of tokens
        n: N-gram size

    Returns:
        List of n-gram tuples
    """
    return list(zip(*[tokens[i:] for i in range(n)]))


def extract_sentences(text: str) -> List[str]:
    """
    Extract sentences from text.

    Args:
        text: Input text

    Returns:
        List of sentences
    """
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)

    from nltk.tokenize import sent_tokenize

    return sent_tokenize(text)
