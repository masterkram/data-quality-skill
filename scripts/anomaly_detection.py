"""
Anomaly and outlier detection methods for data quality.

Functions:
- zscore_outliers: Statistical z-score method (assumes normal distribution)
- iqr_outliers: Interquartile range method (robust to non-normal data)
- modified_zscore_outliers: MAD-based z-score (robust to outliers)
- detect_anomalies: Multi-column anomaly summary
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple


def zscore_outliers(
    df: pd.DataFrame, 
    column: str, 
    threshold: float = 3.0
) -> pd.DataFrame:
    """
    Detect outliers using z-score method.
    
    Z-score measures how many standard deviations a value is from the mean.
    Values with |z| > threshold are flagged as outliers.
    
    Args:
        df: Input DataFrame
        column: Column to analyze
        threshold: Z-score threshold (default 3.0, ~99.7% of normal data)
    
    Returns:
        DataFrame with original data plus 'zscore' and 'is_outlier' columns
    
    Note:
        Assumes approximately normal distribution. Use IQR or modified z-score
        for skewed data or when outliers may affect mean/std.
    """
    result = df.copy()
    values = df[column].dropna()
    
    mean = values.mean()
    std = values.std()
    
    if std == 0:
        result['zscore'] = 0.0
        result['is_outlier'] = False
        return result
    
    result['zscore'] = (df[column] - mean) / std
    result['is_outlier'] = result['zscore'].abs() > threshold
    
    return result


def modified_zscore_outliers(
    df: pd.DataFrame, 
    column: str, 
    threshold: float = 3.5
) -> pd.DataFrame:
    """
    Detect outliers using modified z-score (MAD-based).
    
    Uses Median Absolute Deviation instead of standard deviation.
    More robust when data contains outliers that affect mean/std.
    
    Modified Z = 0.6745 * (x - median) / MAD
    
    Args:
        df: Input DataFrame
        column: Column to analyze
        threshold: Modified z-score threshold (default 3.5)
    
    Returns:
        DataFrame with 'modified_zscore' and 'is_outlier' columns
    """
    result = df.copy()
    values = df[column].dropna()
    
    median = values.median()
    mad = (values - median).abs().median()
    
    if mad == 0:
        result['modified_zscore'] = 0.0
        result['is_outlier'] = False
        return result
    
    result['modified_zscore'] = 0.6745 * (df[column] - median) / mad
    result['is_outlier'] = result['modified_zscore'].abs() > threshold
    
    return result


def iqr_outliers(
    df: pd.DataFrame, 
    column: str, 
    multiplier: float = 1.5
) -> pd.DataFrame:
    """
    Detect outliers using Interquartile Range (IQR) method.
    
    Outliers are values below Q1 - multiplier*IQR or above Q3 + multiplier*IQR.
    
    Args:
        df: Input DataFrame
        column: Column to analyze
        multiplier: IQR multiplier (1.5 = outlier, 3.0 = extreme outlier)
    
    Returns:
        DataFrame with 'iqr_position' and 'is_outlier' columns
        iqr_position: 'below_lower', 'normal', or 'above_upper'
    
    Note:
        Robust to non-normal distributions. Preferred for skewed data.
    """
    result = df.copy()
    values = df[column].dropna()
    
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    
    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr
    
    def classify(x):
        if pd.isna(x):
            return 'missing'
        elif x < lower_bound:
            return 'below_lower'
        elif x > upper_bound:
            return 'above_upper'
        else:
            return 'normal'
    
    result['iqr_position'] = df[column].apply(classify)
    result['is_outlier'] = result['iqr_position'].isin(['below_lower', 'above_upper'])
    result['lower_bound'] = lower_bound
    result['upper_bound'] = upper_bound
    
    return result


def detect_anomalies(
    df: pd.DataFrame, 
    columns: Optional[List[str]] = None,
    method: str = 'iqr',
    threshold: float = None
) -> Dict[str, Dict]:
    """
    Detect anomalies across multiple columns.
    
    Args:
        df: Input DataFrame
        columns: Columns to analyze (default: all numeric columns)
        method: Detection method ('zscore', 'modified_zscore', or 'iqr')
        threshold: Method-specific threshold (uses defaults if None)
    
    Returns:
        Dictionary with anomaly summary per column:
        {
            'column_name': {
                'total_rows': int,
                'outlier_count': int,
                'outlier_pct': float,
                'outlier_indices': list,
                'bounds': tuple  # (lower, upper) for IQR
            }
        }
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    results = {}
    
    for col in columns:
        if col not in df.columns:
            continue
            
        if method == 'zscore':
            thresh = threshold if threshold is not None else 3.0
            analyzed = zscore_outliers(df, col, thresh)
        elif method == 'modified_zscore':
            thresh = threshold if threshold is not None else 3.5
            analyzed = modified_zscore_outliers(df, col, thresh)
        else:  # iqr
            mult = threshold if threshold is not None else 1.5
            analyzed = iqr_outliers(df, col, mult)
        
        outlier_mask = analyzed['is_outlier']
        outlier_indices = df.index[outlier_mask].tolist()
        
        col_result = {
            'total_rows': len(df),
            'non_null_rows': df[col].notna().sum(),
            'outlier_count': outlier_mask.sum(),
            'outlier_pct': 100 * outlier_mask.sum() / len(df) if len(df) > 0 else 0,
            'outlier_indices': outlier_indices,
        }
        
        if method == 'iqr':
            col_result['bounds'] = (
                analyzed['lower_bound'].iloc[0] if len(analyzed) > 0 else None,
                analyzed['upper_bound'].iloc[0] if len(analyzed) > 0 else None
            )
        
        results[col] = col_result
    
    return results


def flag_multivariate_outliers(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    min_outlier_dims: int = 2
) -> pd.DataFrame:
    """
    Flag rows that are outliers in multiple dimensions.
    
    A record with anomalies in multiple columns is more likely to be 
    a true data quality issue vs. natural variation.
    
    Args:
        df: Input DataFrame
        columns: Columns to check (default: all numeric)
        min_outlier_dims: Minimum outlier dimensions to flag row
    
    Returns:
        DataFrame with 'outlier_count' and 'is_multivariate_outlier' columns
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    result = df.copy()
    outlier_flags = pd.DataFrame(index=df.index)
    
    for col in columns:
        if col not in df.columns:
            continue
        analyzed = iqr_outliers(df, col)
        outlier_flags[f'{col}_outlier'] = analyzed['is_outlier']
    
    result['outlier_count'] = outlier_flags.sum(axis=1)
    result['is_multivariate_outlier'] = result['outlier_count'] >= min_outlier_dims
    
    return result


def get_outlier_summary(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Generate summary statistics for outlier detection.
    
    Args:
        df: Input DataFrame
        columns: Columns to analyze (default: all numeric)
    
    Returns:
        Summary DataFrame with stats per column
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    summary_data = []
    
    for col in columns:
        if col not in df.columns:
            continue
            
        values = df[col].dropna()
        
        if len(values) == 0:
            continue
        
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        
        summary_data.append({
            'column': col,
            'count': len(values),
            'mean': values.mean(),
            'std': values.std(),
            'min': values.min(),
            'q1': q1,
            'median': values.median(),
            'q3': q3,
            'max': values.max(),
            'iqr': iqr,
            'lower_fence': q1 - 1.5 * iqr,
            'upper_fence': q3 + 1.5 * iqr,
            'skewness': values.skew(),
        })
    
    return pd.DataFrame(summary_data)


if __name__ == "__main__":
    # Demo with sample data
    np.random.seed(42)
    
    # Create sample data with outliers
    n = 100
    df = pd.DataFrame({
        'normal': np.random.normal(50, 10, n),
        'with_outliers': np.concatenate([
            np.random.normal(50, 10, n-5),
            [100, 105, 0, -5, 150]  # outliers
        ]),
        'skewed': np.random.exponential(10, n),
    })
    
    print("Outlier Summary:")
    print(get_outlier_summary(df))
    
    print("\n\nAnomaly Detection (IQR method):")
    anomalies = detect_anomalies(df)
    for col, info in anomalies.items():
        print(f"\n{col}:")
        print(f"  Outliers: {info['outlier_count']} ({info['outlier_pct']:.1f}%)")
        if 'bounds' in info:
            print(f"  Bounds: {info['bounds']}")
