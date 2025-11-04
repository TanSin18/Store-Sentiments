# Changelog

All notable changes to this project will be documented in this file.

## [2.0.0] - 2024-11-04

### Major Refactoring - Breaking Changes

This version represents a complete refactoring of the codebase with modern architecture and best practices.

### Added

- **Modern Package Structure**
  - Organized into `store_sentiments` package with submodules
  - Proper separation of concerns (scrapers, analysis, visualization, utils)

- **Multiple Sentiment Analysis Models**
  - Transformers (RoBERTa-based) - state-of-the-art accuracy
  - TextBlob - fast baseline model
  - VADER - optimized for social media text
  - Ensemble method - combines all models

- **Modern Web Scraping**
  - Updated to Selenium 4.x with new API syntax
  - Automatic ChromeDriver management with webdriver-manager
  - Robust retry logic and error handling
  - Context manager support

- **CLI Interface**
  - Command-line tools with rich output formatting
  - Commands: `scrape`, `analyze`, `visualize`, `pipeline`
  - Progress bars and interactive console output

- **Configuration Management**
  - YAML-based configuration files
  - Environment variable support (.env)
  - Type-safe config with Pydantic validation
  - Configurable paths, models, and parameters

- **Comprehensive Logging**
  - Structured logging with loguru
  - File and console output
  - Configurable log levels and rotation

- **Utility Modules**
  - Text processing utilities (cleaning, tokenization, n-grams)
  - Data handling (CSV/Excel I/O, validation)
  - Logger setup and configuration

- **Enhanced Visualizations**
  - Word clouds (overall and per sentiment)
  - Word frequency bar charts
  - N-gram analysis (bigrams, trigrams)
  - Sentiment distribution charts
  - Polarity histograms
  - Configurable plot styling

- **Type Safety**
  - Full type hints throughout codebase
  - Dataclasses for structured data
  - Enum types for constants

- **Documentation**
  - Comprehensive README with examples
  - Inline docstrings for all functions
  - Example Jupyter notebook
  - Configuration examples

- **Dependency Management**
  - requirements.txt for pip
  - pyproject.toml for modern packaging
  - Pinned versions for reproducibility

### Changed

- **Architecture**: Moved from monolithic notebooks to modular Python package
- **Selenium**: Updated from deprecated methods to Selenium 4.x syntax
- **API**: New programmatic API with consistent interfaces
- **Error Handling**: Added comprehensive try-catch blocks and retry logic
- **Data Processing**: Improved pandas operations and memory efficiency
- **Configuration**: Moved from hardcoded paths to configurable system

### Deprecated

- Old notebook-based workflow (notebooks preserved for reference)
- Hardcoded file paths and credentials
- Deprecated Selenium methods (find_element_by_*)

### Fixed

- Path portability issues (no more hardcoded Windows paths)
- Selenium compatibility with newer versions
- Missing dependency declarations
- Code duplication across notebooks
- Inconsistent error handling
- Memory inefficiency in batch processing

### Migration Guide

For users of the original notebooks:

1. **Installation**: Install the package with `pip install -e .`
2. **Configuration**: Copy `.env.example` to `.env` and configure paths
3. **CLI Usage**: Use `store-sentiments` command instead of running notebooks
4. **API Usage**: Import from `store_sentiments` package for programmatic use
5. **Data**: Update file paths to use config-based paths

Example migration:

```python
# Old (notebook)
df = pd.read_csv(r"C:\Users\...\data.csv")

# New (package)
from store_sentiments.utils.data_handler import load_csv
from store_sentiments.config import get_config
config = get_config()
df = load_csv(config.paths.raw_data_dir / "data.csv")
```

## [1.0.0] - 2022

### Initial Release

- Jupyter notebooks for sentiment analysis
- Google Maps review scraping with Selenium
- TextBlob-based sentiment analysis
- Custom scoring formula
- Word cloud visualizations
- Focus on Next Generation Stores (NGS) and Remodel Stores
