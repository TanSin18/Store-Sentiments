"""
Setup script for Store Sentiments package.

This file provides backward compatibility with older pip versions.
Modern installations should use pyproject.toml directly.
"""

from setuptools import setup, find_packages

# Read long description from README
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="store-sentiments",
    version="2.0.0",
    author="TanSin18",
    description="Advanced sentiment analysis system for retail store reviews",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/TanSin18/Store-Sentiments",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.9",
    install_requires=[
        "selenium>=4.15.0",
        "webdriver-manager>=4.0.1",
        "beautifulsoup4>=4.12.0",
        "requests>=2.31.0",
        "pandas>=2.1.0",
        "numpy>=1.24.0",
        "openpyxl>=3.1.0",
        "transformers>=4.35.0",
        "torch>=2.1.0",
        "textblob>=0.17.1",
        "vaderSentiment>=3.3.2",
        "nltk>=3.8.1",
        "spacy>=3.7.0",
        "sentence-transformers>=2.2.2",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "wordcloud>=1.9.3",
        "plotly>=5.18.0",
        "python-dotenv>=1.0.0",
        "pydantic>=2.5.0",
        "pyyaml>=6.0.1",
        "click>=8.1.7",
        "rich>=13.7.0",
        "loguru>=0.7.2",
        "tqdm>=4.66.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.3",
            "pytest-cov>=4.1.0",
            "black>=23.12.0",
            "ruff>=0.1.8",
            "jupyter>=1.0.0",
            "ipywidgets>=8.1.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "store-sentiments=store_sentiments.cli:main",
        ],
    },
)
