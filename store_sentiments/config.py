"""
Configuration management for Store Sentiments application.

This module handles loading and validation of configuration from
environment variables, YAML files, and provides type-safe config access.
"""

import os
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings


class PathsConfig(BaseModel):
    """Path configuration."""

    data_dir: Path = Field(default=Path("./data"))
    raw_data_dir: Path = Field(default=Path("./data/raw"))
    processed_data_dir: Path = Field(default=Path("./data/processed"))
    output_dir: Path = Field(default=Path("./data/output"))
    logs_dir: Path = Field(default=Path("./logs"))

    def create_directories(self) -> None:
        """Create all configured directories if they don't exist."""
        for path in [
            self.data_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.output_dir,
            self.logs_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)


class ScrapingConfig(BaseModel):
    """Web scraping configuration."""

    headless_mode: bool = True
    page_load_timeout: int = 30
    implicit_wait: int = 10
    max_reviews_per_store: int = 1000
    retry_attempts: int = 3
    retry_delay: int = 2
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    )


class SentimentThresholds(BaseModel):
    """Sentiment classification thresholds."""

    positive: float = 0.1
    negative: float = -0.1


class CustomWeights(BaseModel):
    """Custom scoring formula weights."""

    rating_weight: float = 1.0
    polarity_weight: float = 5.0


class SentimentConfig(BaseModel):
    """Sentiment analysis configuration."""

    model: Literal["transformers", "textblob", "vader", "ensemble"] = "transformers"
    transformer_model: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    custom_score_enabled: bool = True
    batch_size: int = 32
    thresholds: SentimentThresholds = Field(default_factory=SentimentThresholds)
    custom_weights: CustomWeights = Field(default_factory=CustomWeights)


class NgramConfig(BaseModel):
    """N-gram configuration."""

    min_n: int = Field(default=1, ge=1)
    max_n: int = Field(default=3, ge=1)
    top_n: int = Field(default=20, ge=1)

    @field_validator("max_n")
    @classmethod
    def validate_max_n(cls, v: int, info) -> int:
        """Ensure max_n >= min_n."""
        if hasattr(info.data, "min_n") and v < info.data.get("min_n", 1):
            raise ValueError("max_n must be >= min_n")
        return v


class TextProcessingConfig(BaseModel):
    """Text processing configuration."""

    remove_stopwords: bool = True
    min_word_length: int = 2
    max_word_length: int = 50
    language: str = "english"
    ngrams: NgramConfig = Field(default_factory=NgramConfig)


class WordCloudConfig(BaseModel):
    """Word cloud visualization configuration."""

    width: int = 1600
    height: int = 800
    background_color: str = "white"
    max_words: int = 200
    colormap: str = "viridis"


class VisualizationConfig(BaseModel):
    """Visualization configuration."""

    wordcloud: WordCloudConfig = Field(default_factory=WordCloudConfig)
    plot_style: str = "seaborn-v0_8-darkgrid"
    figure_dpi: int = 300


class LoggingConfig(BaseModel):
    """Logging configuration."""

    level: str = "INFO"
    format: str = (
        "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | "
        "{name}:{function}:{line} - {message}"
    )
    rotation: str = "500 MB"
    retention: str = "10 days"


class ProcessingConfig(BaseModel):
    """Data processing configuration."""

    max_workers: int = Field(default=4, ge=1)
    batch_size: int = Field(default=100, ge=1)
    enable_progress_bar: bool = True


class Config(BaseSettings):
    """Main configuration class."""

    paths: PathsConfig = Field(default_factory=PathsConfig)
    scraping: ScrapingConfig = Field(default_factory=ScrapingConfig)
    sentiment: SentimentConfig = Field(default_factory=SentimentConfig)
    text_processing: TextProcessingConfig = Field(default_factory=TextProcessingConfig)
    visualization: VisualizationConfig = Field(default_factory=VisualizationConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)

    # Optional environment overrides
    google_api_key: Optional[str] = None
    chrome_driver_path: Optional[str] = None

    class Config:
        """Pydantic configuration."""

        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "allow"

    @classmethod
    def from_yaml(cls, config_path: Path | str = "config/config.yaml") -> "Config":
        """
        Load configuration from YAML file.

        Args:
            config_path: Path to YAML configuration file

        Returns:
            Config instance
        """
        config_path = Path(config_path)
        if not config_path.exists():
            # Return default config if file doesn't exist
            return cls()

        with open(config_path, "r") as f:
            yaml_config = yaml.safe_load(f)

        return cls(**yaml_config)

    def initialize(self) -> None:
        """Initialize configuration (create directories, etc.)."""
        self.paths.create_directories()


# Global configuration instance
_config: Optional[Config] = None


def get_config() -> Config:
    """
    Get the global configuration instance.

    Returns:
        Config instance
    """
    global _config
    if _config is None:
        # Try to load from YAML, fallback to defaults
        config_path = Path("config/config.yaml")
        if config_path.exists():
            _config = Config.from_yaml(config_path)
        else:
            _config = Config()
        _config.initialize()
    return _config


def reset_config() -> None:
    """Reset the global configuration instance."""
    global _config
    _config = None
