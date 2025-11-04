"""
Data handling utilities for Store Sentiments application.

This module provides utilities for loading, saving, and manipulating data.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
from loguru import logger

from store_sentiments.config import get_config


def load_csv(
    file_path: Union[str, Path],
    encoding: str = "utf-8",
    **kwargs,
) -> pd.DataFrame:
    """
    Load data from CSV file.

    Args:
        file_path: Path to CSV file
        encoding: File encoding
        **kwargs: Additional arguments for pandas.read_csv

    Returns:
        DataFrame with loaded data
    """
    try:
        df = pd.read_csv(file_path, encoding=encoding, **kwargs)
        logger.info(f"Loaded {len(df)} rows from {file_path}")
        return df
    except Exception as e:
        logger.error(f"Error loading CSV {file_path}: {e}")
        raise


def save_csv(
    df: pd.DataFrame,
    file_path: Union[str, Path],
    encoding: str = "utf-8",
    index: bool = False,
    **kwargs,
) -> None:
    """
    Save DataFrame to CSV file.

    Args:
        df: DataFrame to save
        file_path: Output file path
        encoding: File encoding
        index: Whether to save index
        **kwargs: Additional arguments for pandas.to_csv
    """
    try:
        # Ensure parent directory exists
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        df.to_csv(file_path, encoding=encoding, index=index, **kwargs)
        logger.info(f"Saved {len(df)} rows to {file_path}")
    except Exception as e:
        logger.error(f"Error saving CSV {file_path}: {e}")
        raise


def load_excel(
    file_path: Union[str, Path],
    sheet_name: Optional[Union[str, int]] = 0,
    **kwargs,
) -> pd.DataFrame:
    """
    Load data from Excel file.

    Args:
        file_path: Path to Excel file
        sheet_name: Sheet name or index
        **kwargs: Additional arguments for pandas.read_excel

    Returns:
        DataFrame with loaded data
    """
    try:
        df = pd.read_excel(file_path, sheet_name=sheet_name, **kwargs)
        logger.info(f"Loaded {len(df)} rows from {file_path}")
        return df
    except Exception as e:
        logger.error(f"Error loading Excel {file_path}: {e}")
        raise


def save_excel(
    df: pd.DataFrame,
    file_path: Union[str, Path],
    sheet_name: str = "Sheet1",
    index: bool = False,
    **kwargs,
) -> None:
    """
    Save DataFrame to Excel file.

    Args:
        df: DataFrame to save
        file_path: Output file path
        sheet_name: Sheet name
        index: Whether to save index
        **kwargs: Additional arguments for pandas.to_excel
    """
    try:
        # Ensure parent directory exists
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        df.to_excel(file_path, sheet_name=sheet_name, index=index, **kwargs)
        logger.info(f"Saved {len(df)} rows to {file_path}")
    except Exception as e:
        logger.error(f"Error saving Excel {file_path}: {e}")
        raise


def validate_dataframe(
    df: pd.DataFrame,
    required_columns: List[str],
) -> bool:
    """
    Validate that DataFrame has required columns.

    Args:
        df: DataFrame to validate
        required_columns: List of required column names

    Returns:
        True if valid, raises ValueError otherwise
    """
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    return True


def clean_dataframe(
    df: pd.DataFrame,
    drop_duplicates: bool = True,
    drop_na_columns: Optional[List[str]] = None,
    fill_na: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Clean DataFrame by removing duplicates and handling missing values.

    Args:
        df: Input DataFrame
        drop_duplicates: Whether to drop duplicate rows
        drop_na_columns: Columns to check for NA values before dropping
        fill_na: Dictionary mapping column names to fill values

    Returns:
        Cleaned DataFrame
    """
    df = df.copy()

    # Drop duplicates
    if drop_duplicates:
        original_len = len(df)
        df = df.drop_duplicates()
        dropped = original_len - len(df)
        if dropped > 0:
            logger.info(f"Dropped {dropped} duplicate rows")

    # Drop rows with NA in specific columns
    if drop_na_columns:
        original_len = len(df)
        df = df.dropna(subset=drop_na_columns)
        dropped = original_len - len(df)
        if dropped > 0:
            logger.info(f"Dropped {dropped} rows with NA values")

    # Fill NA values
    if fill_na:
        df = df.fillna(fill_na)
        logger.info(f"Filled NA values: {fill_na}")

    return df


def merge_dataframes(
    dfs: List[pd.DataFrame],
    how: str = "outer",
    on: Optional[Union[str, List[str]]] = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Merge multiple DataFrames.

    Args:
        dfs: List of DataFrames to merge
        how: Type of merge (inner, outer, left, right)
        on: Column(s) to merge on
        **kwargs: Additional arguments for pandas.merge

    Returns:
        Merged DataFrame
    """
    if not dfs:
        raise ValueError("No DataFrames provided")

    if len(dfs) == 1:
        return dfs[0]

    result = dfs[0]
    for df in dfs[1:]:
        result = pd.merge(result, df, how=how, on=on, **kwargs)
        logger.info(f"Merged DataFrames - Result shape: {result.shape}")

    return result


def get_summary_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Get summary statistics for DataFrame.

    Args:
        df: Input DataFrame

    Returns:
        Dictionary with summary statistics
    """
    stats = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024**2,
    }

    # Numeric columns statistics
    numeric_cols = df.select_dtypes(include=["number"]).columns
    if len(numeric_cols) > 0:
        stats["numeric_summary"] = df[numeric_cols].describe().to_dict()

    return stats


def batch_process_dataframe(
    df: pd.DataFrame,
    batch_size: Optional[int] = None,
) -> List[pd.DataFrame]:
    """
    Split DataFrame into batches for processing.

    Args:
        df: Input DataFrame
        batch_size: Size of each batch (from config if not provided)

    Returns:
        List of DataFrame batches
    """
    if batch_size is None:
        config = get_config()
        batch_size = config.processing.batch_size

    batches = []
    for i in range(0, len(df), batch_size):
        batch = df.iloc[i : i + batch_size]
        batches.append(batch)

    logger.info(f"Split DataFrame into {len(batches)} batches")
    return batches
