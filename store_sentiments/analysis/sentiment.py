"""
Sentiment analysis module with multiple analyzers.

This module provides sentiment analysis using:
- Transformers (RoBERTa-based models)
- TextBlob
- VADER
- Ensemble methods
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Union

import pandas as pd
import torch
from loguru import logger
from textblob import TextBlob
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline,
)
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from store_sentiments.config import get_config


class SentimentLabel(Enum):
    """Sentiment classification labels."""

    POSITIVE = "Positive"
    NEGATIVE = "Negative"
    NEUTRAL = "Neutral"


@dataclass
class SentimentScore:
    """Data class for sentiment analysis results."""

    text: str
    polarity: float  # -1 to 1
    sentiment: SentimentLabel
    confidence: float  # 0 to 1
    raw_scores: Optional[dict] = None
    custom_score: Optional[float] = None


class BaseSentimentAnalyzer(ABC):
    """Base class for sentiment analyzers."""

    def __init__(self):
        """Initialize the analyzer."""
        self.config = get_config()

    @abstractmethod
    def analyze(self, text: str) -> SentimentScore:
        """
        Analyze sentiment of a single text.

        Args:
            text: Input text

        Returns:
            SentimentScore object
        """
        pass

    def analyze_batch(self, texts: List[str]) -> List[SentimentScore]:
        """
        Analyze sentiment of multiple texts.

        Args:
            texts: List of input texts

        Returns:
            List of SentimentScore objects
        """
        results = []
        for text in tqdm(texts, desc="Analyzing sentiment"):
            results.append(self.analyze(text))
        return results

    def _classify_sentiment(self, polarity: float) -> SentimentLabel:
        """
        Classify sentiment based on polarity score.

        Args:
            polarity: Polarity score (-1 to 1)

        Returns:
            SentimentLabel
        """
        thresholds = self.config.sentiment.thresholds

        if polarity > thresholds.positive:
            return SentimentLabel.POSITIVE
        elif polarity < thresholds.negative:
            return SentimentLabel.NEGATIVE
        else:
            return SentimentLabel.NEUTRAL


class TransformerSentimentAnalyzer(BaseSentimentAnalyzer):
    """Sentiment analyzer using transformer models (RoBERTa)."""

    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize the transformer analyzer.

        Args:
            model_name: Name of the transformer model to use
        """
        super().__init__()

        if model_name is None:
            model_name = self.config.sentiment.transformer_model

        logger.info(f"Loading transformer model: {model_name}")

        # Check for GPU availability
        self.device = 0 if torch.cuda.is_available() else -1
        device_name = "GPU" if self.device == 0 else "CPU"
        logger.info(f"Using device: {device_name}")

        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)

        # Create pipeline
        self.pipeline = pipeline(
            "sentiment-analysis",
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,
            truncation=True,
            max_length=512,
        )

        logger.info("Transformer model loaded successfully")

    def analyze(self, text: str) -> SentimentScore:
        """
        Analyze sentiment using transformer model.

        Args:
            text: Input text

        Returns:
            SentimentScore object
        """
        if not text or not isinstance(text, str):
            return SentimentScore(
                text="",
                polarity=0.0,
                sentiment=SentimentLabel.NEUTRAL,
                confidence=0.0,
            )

        try:
            # Get prediction
            result = self.pipeline(text[:512])[0]  # Truncate to model's max length

            # Map label to polarity
            label = result["label"].upper()
            confidence = result["score"]

            # Convert to polarity scale (-1 to 1)
            if "NEGATIVE" in label:
                polarity = -confidence
                sentiment = SentimentLabel.NEGATIVE
            elif "POSITIVE" in label:
                polarity = confidence
                sentiment = SentimentLabel.POSITIVE
            else:
                polarity = 0.0
                sentiment = SentimentLabel.NEUTRAL

            return SentimentScore(
                text=text,
                polarity=polarity,
                sentiment=sentiment,
                confidence=confidence,
                raw_scores={"label": label, "score": confidence},
            )

        except Exception as e:
            logger.error(f"Error analyzing text: {e}")
            return SentimentScore(
                text=text,
                polarity=0.0,
                sentiment=SentimentLabel.NEUTRAL,
                confidence=0.0,
            )

    def analyze_batch(self, texts: List[str]) -> List[SentimentScore]:
        """
        Analyze sentiment of multiple texts efficiently.

        Args:
            texts: List of input texts

        Returns:
            List of SentimentScore objects
        """
        results = []

        # Process in batches
        batch_size = self.config.sentiment.batch_size

        for i in tqdm(range(0, len(texts), batch_size), desc="Analyzing sentiment"):
            batch = texts[i : i + batch_size]

            # Filter out empty texts
            valid_texts = [text[:512] if text else "" for text in batch]

            try:
                predictions = self.pipeline(valid_texts)

                for text, pred in zip(batch, predictions):
                    label = pred["label"].upper()
                    confidence = pred["score"]

                    # Convert to polarity
                    if "NEGATIVE" in label:
                        polarity = -confidence
                        sentiment = SentimentLabel.NEGATIVE
                    elif "POSITIVE" in label:
                        polarity = confidence
                        sentiment = SentimentLabel.POSITIVE
                    else:
                        polarity = 0.0
                        sentiment = SentimentLabel.NEUTRAL

                    results.append(
                        SentimentScore(
                            text=text,
                            polarity=polarity,
                            sentiment=sentiment,
                            confidence=confidence,
                            raw_scores={"label": label, "score": confidence},
                        )
                    )

            except Exception as e:
                logger.error(f"Error in batch processing: {e}")
                # Add neutral scores for failed batch
                for text in batch:
                    results.append(
                        SentimentScore(
                            text=text,
                            polarity=0.0,
                            sentiment=SentimentLabel.NEUTRAL,
                            confidence=0.0,
                        )
                    )

        return results


class TextBlobSentimentAnalyzer(BaseSentimentAnalyzer):
    """Sentiment analyzer using TextBlob."""

    def analyze(self, text: str) -> SentimentScore:
        """
        Analyze sentiment using TextBlob.

        Args:
            text: Input text

        Returns:
            SentimentScore object
        """
        if not text or not isinstance(text, str):
            return SentimentScore(
                text="",
                polarity=0.0,
                sentiment=SentimentLabel.NEUTRAL,
                confidence=0.0,
            )

        try:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity

            sentiment = self._classify_sentiment(polarity)

            # Use subjectivity as a proxy for confidence
            # More subjective text might indicate stronger sentiment
            confidence = abs(polarity)

            return SentimentScore(
                text=text,
                polarity=polarity,
                sentiment=sentiment,
                confidence=confidence,
                raw_scores={
                    "polarity": polarity,
                    "subjectivity": subjectivity,
                },
            )

        except Exception as e:
            logger.error(f"Error analyzing text: {e}")
            return SentimentScore(
                text=text,
                polarity=0.0,
                sentiment=SentimentLabel.NEUTRAL,
                confidence=0.0,
            )


class VADERSentimentAnalyzer(BaseSentimentAnalyzer):
    """Sentiment analyzer using VADER."""

    def __init__(self):
        """Initialize VADER analyzer."""
        super().__init__()
        self.analyzer = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> SentimentScore:
        """
        Analyze sentiment using VADER.

        Args:
            text: Input text

        Returns:
            SentimentScore object
        """
        if not text or not isinstance(text, str):
            return SentimentScore(
                text="",
                polarity=0.0,
                sentiment=SentimentLabel.NEUTRAL,
                confidence=0.0,
            )

        try:
            scores = self.analyzer.polarity_scores(text)
            compound = scores["compound"]

            sentiment = self._classify_sentiment(compound)
            confidence = abs(compound)

            return SentimentScore(
                text=text,
                polarity=compound,
                sentiment=sentiment,
                confidence=confidence,
                raw_scores=scores,
            )

        except Exception as e:
            logger.error(f"Error analyzing text: {e}")
            return SentimentScore(
                text=text,
                polarity=0.0,
                sentiment=SentimentLabel.NEUTRAL,
                confidence=0.0,
            )


class EnsembleSentimentAnalyzer(BaseSentimentAnalyzer):
    """Ensemble sentiment analyzer combining multiple methods."""

    def __init__(self, use_transformers: bool = True):
        """
        Initialize ensemble analyzer.

        Args:
            use_transformers: Whether to include transformer model (slower but more accurate)
        """
        super().__init__()
        self.textblob = TextBlobSentimentAnalyzer()
        self.vader = VADERSentimentAnalyzer()
        self.transformer = None

        if use_transformers:
            try:
                self.transformer = TransformerSentimentAnalyzer()
            except Exception as e:
                logger.warning(f"Could not load transformer model: {e}")

    def analyze(self, text: str) -> SentimentScore:
        """
        Analyze sentiment using ensemble method.

        Args:
            text: Input text

        Returns:
            SentimentScore object
        """
        if not text or not isinstance(text, str):
            return SentimentScore(
                text="",
                polarity=0.0,
                sentiment=SentimentLabel.NEUTRAL,
                confidence=0.0,
            )

        # Get scores from all analyzers
        textblob_score = self.textblob.analyze(text)
        vader_score = self.vader.analyze(text)

        polarities = [textblob_score.polarity, vader_score.polarity]
        confidences = [textblob_score.confidence, vader_score.confidence]

        if self.transformer:
            transformer_score = self.transformer.analyze(text)
            polarities.append(transformer_score.polarity)
            confidences.append(transformer_score.confidence)

        # Calculate weighted average
        avg_polarity = sum(polarities) / len(polarities)
        avg_confidence = sum(confidences) / len(confidences)

        sentiment = self._classify_sentiment(avg_polarity)

        return SentimentScore(
            text=text,
            polarity=avg_polarity,
            sentiment=sentiment,
            confidence=avg_confidence,
            raw_scores={
                "textblob": textblob_score.polarity,
                "vader": vader_score.polarity,
                "transformer": transformer_score.polarity if self.transformer else None,
            },
        )


def get_sentiment_analyzer(
    model_type: Optional[str] = None,
) -> BaseSentimentAnalyzer:
    """
    Factory function to get sentiment analyzer.

    Args:
        model_type: Type of analyzer (transformers, textblob, vader, ensemble)

    Returns:
        Sentiment analyzer instance
    """
    config = get_config()
    model_type = model_type or config.sentiment.model

    analyzers = {
        "transformers": TransformerSentimentAnalyzer,
        "textblob": TextBlobSentimentAnalyzer,
        "vader": VADERSentimentAnalyzer,
        "ensemble": EnsembleSentimentAnalyzer,
    }

    analyzer_class = analyzers.get(model_type.lower())
    if analyzer_class is None:
        logger.warning(f"Unknown analyzer type: {model_type}, using TextBlob")
        analyzer_class = TextBlobSentimentAnalyzer

    return analyzer_class()


def calculate_custom_score(rating: float, polarity: float) -> float:
    """
    Calculate custom sentiment score combining rating and polarity.

    This replicates the original formula: (Rating * Rating) + (Polarity * 5)

    Args:
        rating: Star rating (1-5)
        polarity: Sentiment polarity (-1 to 1)

    Returns:
        Custom score
    """
    config = get_config()
    weights = config.sentiment.custom_weights

    return (rating * rating * weights.rating_weight) + (
        polarity * 5 * weights.polarity_weight
    )


def analyze_dataframe(
    df: pd.DataFrame,
    text_column: str,
    rating_column: Optional[str] = None,
    analyzer_type: Optional[str] = None,
) -> pd.DataFrame:
    """
    Analyze sentiment for a DataFrame.

    Args:
        df: Input DataFrame
        text_column: Name of column containing text
        rating_column: Name of column containing ratings (optional)
        analyzer_type: Type of analyzer to use

    Returns:
        DataFrame with sentiment columns added
    """
    # Get analyzer
    analyzer = get_sentiment_analyzer(analyzer_type)

    # Analyze texts
    texts = df[text_column].fillna("").tolist()
    results = analyzer.analyze_batch(texts)

    # Add results to DataFrame
    df = df.copy()
    df["polarity"] = [r.polarity for r in results]
    df["sentiment"] = [r.sentiment.value for r in results]
    df["confidence"] = [r.confidence for r in results]

    # Calculate custom score if rating available
    if rating_column and rating_column in df.columns:
        config = get_config()
        if config.sentiment.custom_score_enabled:
            df["custom_score"] = df.apply(
                lambda row: calculate_custom_score(
                    row[rating_column], row["polarity"]
                ),
                axis=1,
            )

    logger.info(f"Analyzed sentiment for {len(df)} texts")
    return df
