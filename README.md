# Store Sentiments - Advanced Retail Review Analysis

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A modern, production-ready sentiment analysis system for analyzing retail store reviews. This refactored version features modular architecture, multiple state-of-the-art NLP models, and a comprehensive CLI.

## 🎯 Background

### Business Context

- **Next Generation Stores (NGS)** metrics show a **2.5% increase in transactions** since inception
- Goal: Identify factors driving increased store visits to use as conversion levers for maintaining/increasing traffic
- Approach: Combine quantitative metrics with qualitative sentiment analysis to answer:
  - "What aspects of the store impact customer visits positively and negatively?"
  - "What are the drivers of initial and consecutive purchases?"

**Historical Notes:**
- Initially focused on NGS stores
- Expanded to all stores
- 2022 Edit: Focus shifted to Remodel Stores

## ✨ Features

### 🆕 Version 2.0 Improvements

This refactored version includes:

- **Modern Architecture**: Modular Python package structure with clear separation of concerns
- **Multiple NLP Models**:
  - 🤗 Transformers (RoBERTa-based, state-of-the-art)
  - TextBlob (lightweight)
  - VADER (social media optimized)
  - Ensemble methods
- **Modern Selenium 4.x**: Updated web scraping with new API syntax
- **CLI Interface**: Easy-to-use command-line tools with rich output
- **Configuration Management**: YAML/environment-based config with validation
- **Comprehensive Logging**: Structured logging with loguru
- **Error Handling**: Robust retry logic and error management
- **Type Safety**: Full type hints throughout
- **Batch Processing**: Efficient GPU-accelerated sentiment analysis
- **Rich Visualizations**: Word clouds, frequency analysis, sentiment distributions

## 📁 Project Structure

```
Store-Sentiments/
├── store_sentiments/           # Main package
│   ├── scrapers/              # Web scraping modules
│   │   └── google_reviews.py # Google Maps scraper (Selenium 4.x)
│   ├── analysis/              # Analysis modules
│   │   └── sentiment.py       # Sentiment analysis (Transformers/TextBlob/VADER)
│   ├── visualization/         # Visualization modules
│   │   └── wordcloud_viz.py   # Word clouds and frequency plots
│   ├── utils/                 # Utility modules
│   │   ├── logger.py          # Logging configuration
│   │   ├── text_processing.py # Text cleaning and NLP utilities
│   │   └── data_handler.py    # Data I/O utilities
│   ├── config.py              # Configuration management
│   └── cli.py                 # Command-line interface
├── config/                    # Configuration files
│   └── config.yaml           # Main configuration
├── data/                     # Data directories
│   ├── raw/                  # Raw scraped data
│   ├── processed/            # Processed/analyzed data
│   └── output/               # Final outputs and visualizations
├── notebooks/                # Jupyter notebooks (examples)
├── tests/                    # Unit tests
├── requirements.txt          # Dependencies
├── pyproject.toml           # Modern Python packaging
└── README.md                # This file
```

## 🚀 Quick Start

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/TanSin18/Store-Sentiments.git
cd Store-Sentiments
```

2. **Create a virtual environment (recommended):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Install the package:**
```bash
pip install -e .
```

5. **Download required models:**
```bash
# spaCy language model
python -m spacy download en_core_web_sm

# NLTK data (automatically downloaded on first use)
```

6. **Set up configuration (optional):**
```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your preferences
```

## 💻 Usage

### Command-Line Interface

The package provides a comprehensive CLI with several commands:

#### 1. Complete Pipeline (Recommended)

Run the full workflow: scrape → analyze → visualize

```bash
store-sentiments pipeline \
  --url "https://www.google.com/maps/place/..." \
  --name "Store Name" \
  --model transformers \
  --max-reviews 500
```

#### 2. Scrape Reviews Only

```bash
store-sentiments scrape \
  --url "https://www.google.com/maps/place/..." \
  --name "Store Name" \
  --output data/raw/store_reviews.csv \
  --max-reviews 500
```

#### 3. Analyze Sentiment

```bash
store-sentiments analyze \
  --input data/raw/store_reviews.csv \
  --output data/processed/analyzed.csv \
  --model transformers \
  --text-column review_text \
  --rating-column rating
```

**Available models:**
- `transformers` - RoBERTa-based (most accurate, GPU-accelerated)
- `textblob` - Rule-based (fast, good baseline)
- `vader` - Lexicon-based (optimized for social media)
- `ensemble` - Combines all models (most robust)

#### 4. Create Visualizations

```bash
store-sentiments visualize \
  --input data/processed/analyzed.csv \
  --output-dir data/output/visualizations \
  --text-column review_text \
  --sentiment-column sentiment
```

### Python API

You can also use the package programmatically:

```python
from store_sentiments.scrapers.google_reviews import scrape_store_reviews
from store_sentiments.analysis.sentiment import analyze_dataframe
from store_sentiments.visualization.wordcloud_viz import create_wordcloud

# Scrape reviews
reviews = scrape_store_reviews(
    store_url="https://www.google.com/maps/...",
    store_name="My Store",
    max_reviews=500
)

# Convert to DataFrame
import pandas as pd
df = pd.DataFrame([vars(r) for r in reviews])

# Analyze sentiment
df = analyze_dataframe(
    df,
    text_column="review_text",
    rating_column="rating",
    analyzer_type="transformers"
)

# Create visualizations
create_wordcloud(
    df["review_text"].tolist(),
    output_path="wordcloud.png",
    title="Customer Reviews"
)
```

## ⚙️ Configuration

Configuration can be managed through:

1. **YAML file** (`config/config.yaml`)
2. **Environment variables** (`.env`)
3. **Command-line arguments**

Example configuration:

```yaml
# config/config.yaml
sentiment:
  model: "transformers"
  transformer_model: "cardiffnlp/twitter-roberta-base-sentiment-latest"
  batch_size: 32

scraping:
  headless_mode: true
  max_reviews_per_store: 1000
  retry_attempts: 3

visualization:
  wordcloud:
    width: 1600
    height: 800
    max_words: 200
```

## 📊 Output Examples

The pipeline generates:

1. **Raw Reviews** (CSV)
   - Reviewer name, rating, review text, date
   - Store information
   - Scraping metadata

2. **Analyzed Reviews** (CSV)
   - All raw data plus:
   - Sentiment polarity (-1 to 1)
   - Sentiment label (Positive/Neutral/Negative)
   - Confidence score
   - Custom composite score

3. **Visualizations** (PNG)
   - Word clouds (overall and per sentiment)
   - Word frequency bar charts
   - N-gram frequency analysis (bigrams, trigrams)
   - Sentiment distribution charts
   - Polarity histograms

## 🔧 Development

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
# Format with black
black store_sentiments/

# Lint with ruff
ruff check store_sentiments/
```

### Building Documentation

```bash
# Install docs dependencies
pip install -e ".[dev]"

# View in Jupyter
jupyter notebook notebooks/
```

## 📈 Model Performance

| Model | Accuracy | Speed | GPU Required | Best For |
|-------|----------|-------|--------------|----------|
| **Transformers** | ⭐⭐⭐⭐⭐ | ⭐⭐ | Recommended | Highest accuracy |
| **VADER** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | No | Social media, informal text |
| **TextBlob** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | No | Quick baseline |
| **Ensemble** | ⭐⭐⭐⭐⭐ | ⭐⭐ | Recommended | Maximum robustness |

## 🐛 Troubleshooting

### Common Issues

1. **ChromeDriver errors:**
   - The package uses `webdriver-manager` to automatically download ChromeDriver
   - Ensure Chrome browser is installed
   - For headless servers, use `--headless` flag

2. **Out of memory (GPU):**
   - Reduce `batch_size` in config
   - Use CPU-only mode: set `CUDA_VISIBLE_DEVICES=""`
   - Use lighter models: `textblob` or `vader`

3. **NLTK data not found:**
   - Data auto-downloads on first use
   - Manual download: `python -c "import nltk; nltk.download('all')"`

4. **Transformers model download:**
   - First run downloads ~500MB model
   - Subsequent runs use cached model
   - Set `HF_HOME` environment variable for custom cache location

## 📝 Original Notebooks

The original Jupyter notebooks are preserved for reference:
- `Google_Reveiws_Exrtraction.ipynb` - Original scraping code
- `NGS_Sentiment_TextBlob_CustomScore.ipynb` - Original sentiment analysis
- `WordFreq_WordCloud.ipynb` - Original text analysis
- `Scrapping_Selenium_Trial*.ipynb` - Scraping prototypes

See `notebooks/` for updated example notebooks using the refactored code.

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Original implementation by TanSin18
- Transformer models from [Hugging Face](https://huggingface.co/)
- VADER sentiment from [vaderSentiment](https://github.com/cjhutto/vaderSentiment)
- TextBlob from [textblob](https://textblob.readthedocs.io/)

## 📧 Contact

For questions or issues, please open an issue on GitHub.

---

**Version 2.0** - Refactored with modern architecture and state-of-the-art NLP models.
