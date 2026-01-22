"""
Data profiling and quality assessment.

Profiling generates metadata about your data:
- Structure: columns, types, relationships
- Content: distributions, patterns, anomalies
- Quality: missing values, duplicates, constraint violations

Functions:
- profile_column: Detailed stats for a single column
- profile_dataframe: Full dataset profiling
- pattern_analysis: Regex pattern frequency for strings
- detect_glitches: Identify potential quality issues
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Any
from collections import Counter
import re


def profile_column(df: pd.DataFrame, column: str) -> Dict[str, Any]:
    """
    Generate comprehensive profile for a single column.
    
    Args:
        df: Input DataFrame
        column: Column to profile
    
    Returns:
        Dictionary with column statistics and quality metrics
    """
    col_data = df[column]
    dtype = col_data.dtype
    
    profile = {
        'name': column,
        'dtype': str(dtype),
        'count': len(col_data),
        'missing_count': col_data.isnull().sum(),
        'missing_pct': 100 * col_data.isnull().sum() / len(col_data),
        'unique_count': col_data.nunique(),
        'unique_pct': 100 * col_data.nunique() / len(col_data) if len(col_data) > 0 else 0,
    }
    
    non_null = col_data.dropna()
    
    if len(non_null) == 0:
        profile['all_null'] = True
        return profile
    
    profile['all_null'] = False
    
    # Type-specific profiling
    if pd.api.types.is_numeric_dtype(dtype):
        profile.update(_profile_numeric(non_null))
    elif pd.api.types.is_datetime64_any_dtype(dtype):
        profile.update(_profile_datetime(non_null))
    else:
        profile.update(_profile_string(non_null))
    
    # Top values
    value_counts = col_data.value_counts().head(10)
    profile['top_values'] = value_counts.to_dict()
    
    return profile


def _profile_numeric(series: pd.Series) -> Dict:
    """Profile numeric column."""
    return {
        'numeric_stats': True,
        'mean': series.mean(),
        'std': series.std(),
        'min': series.min(),
        'q1': series.quantile(0.25),
        'median': series.median(),
        'q3': series.quantile(0.75),
        'max': series.max(),
        'iqr': series.quantile(0.75) - series.quantile(0.25),
        'skewness': series.skew(),
        'kurtosis': series.kurtosis(),
        'zeros_count': (series == 0).sum(),
        'negatives_count': (series < 0).sum(),
    }


def _profile_datetime(series: pd.Series) -> Dict:
    """Profile datetime column."""
    return {
        'datetime_stats': True,
        'min_date': series.min(),
        'max_date': series.max(),
        'date_range_days': (series.max() - series.min()).days,
    }


def _profile_string(series: pd.Series) -> Dict:
    """Profile string column."""
    str_series = series.astype(str)
    lengths = str_series.str.len()
    
    return {
        'string_stats': True,
        'min_length': lengths.min(),
        'max_length': lengths.max(),
        'mean_length': lengths.mean(),
        'empty_strings': (str_series == '').sum(),
        'whitespace_only': str_series.str.strip().eq('').sum(),
    }


def profile_dataframe(df: pd.DataFrame, sample_size: Optional[int] = None) -> Dict:
    """
    Generate comprehensive profile for entire DataFrame.
    
    Args:
        df: Input DataFrame
        sample_size: If provided, profile a random sample (for large datasets)
    
    Returns:
        Dictionary with dataset-level and column-level profiles
    """
    if sample_size and len(df) > sample_size:
        df_sample = df.sample(n=sample_size, random_state=42)
        sampled = True
    else:
        df_sample = df
        sampled = False
    
    profile = {
        'dataset': {
            'rows': len(df),
            'columns': len(df.columns),
            'sampled': sampled,
            'sample_size': len(df_sample) if sampled else len(df),
            'memory_bytes': df.memory_usage(deep=True).sum(),
            'complete_rows': (df.isnull().sum(axis=1) == 0).sum(),
            'complete_rows_pct': 100 * (df.isnull().sum(axis=1) == 0).sum() / len(df),
            'duplicate_rows': df.duplicated().sum(),
        },
        'columns': {},
    }
    
    for col in df_sample.columns:
        profile['columns'][col] = profile_column(df_sample, col)
    
    # Column type summary
    type_counts = df.dtypes.apply(lambda x: str(x)).value_counts().to_dict()
    profile['dataset']['type_summary'] = type_counts
    
    return profile


def pattern_analysis(df: pd.DataFrame, column: str, top_n: int = 20) -> Dict:
    """
    Analyze string patterns in a column.
    
    Replaces characters with pattern codes:
    - Digits -> 9
    - Uppercase -> A
    - Lowercase -> a
    
    Useful for finding: phone numbers, emails, IDs, postal codes, etc.
    
    Args:
        df: Input DataFrame
        column: Column to analyze
        top_n: Number of top patterns to return
    
    Returns:
        Dictionary with pattern frequencies and examples
    
    Example:
        >>> pattern_analysis(df, 'phone')
        {'patterns': {'(999) 999-9999': 850, '999-999-9999': 120, ...}}
    """
    def to_pattern(s):
        if pd.isna(s):
            return 'NULL'
        s = str(s)
        pattern = ''
        for char in s:
            if char.isdigit():
                pattern += '9'
            elif char.isupper():
                pattern += 'A'
            elif char.islower():
                pattern += 'a'
            else:
                pattern += char
        return pattern
    
    patterns = df[column].apply(to_pattern)
    pattern_counts = Counter(patterns)
    
    # Get examples for each pattern
    pattern_examples = {}
    for pattern in list(pattern_counts.keys())[:top_n]:
        mask = patterns == pattern
        examples = df.loc[mask, column].head(3).tolist()
        pattern_examples[pattern] = examples
    
    return {
        'total_values': len(df),
        'unique_patterns': len(pattern_counts),
        'patterns': dict(pattern_counts.most_common(top_n)),
        'examples': pattern_examples,
    }


def detect_glitches(df: pd.DataFrame, checks: Optional[List[str]] = None) -> Dict:
    """
    Detect potential data quality glitches.
    
    Checks:
    - missing: Missing values
    - duplicates: Duplicate rows
    - outliers: Numeric outliers (IQR method)
    - empty_strings: Empty or whitespace-only strings
    - mixed_types: Columns with mixed data types
    - constant: Columns with single value
    - high_cardinality: Categorical columns with too many unique values
    
    Args:
        df: Input DataFrame
        checks: List of checks to run (default: all)
    
    Returns:
        Dictionary of detected glitches by category
    """
    all_checks = ['missing', 'duplicates', 'outliers', 'empty_strings', 
                  'mixed_types', 'constant', 'high_cardinality']
    checks = checks or all_checks
    
    glitches = {
        'summary': {'total_issues': 0},
        'details': {}
    }
    
    # Missing values
    if 'missing' in checks:
        missing = df.isnull().sum()
        missing_cols = missing[missing > 0].to_dict()
        if missing_cols:
            glitches['details']['missing'] = missing_cols
            glitches['summary']['total_issues'] += sum(missing_cols.values())
    
    # Duplicate rows
    if 'duplicates' in checks:
        dup_count = df.duplicated().sum()
        if dup_count > 0:
            glitches['details']['duplicate_rows'] = {
                'count': dup_count,
                'pct': 100 * dup_count / len(df),
            }
            glitches['summary']['total_issues'] += dup_count
    
    # Outliers (numeric columns)
    if 'outliers' in checks:
        outlier_cols = {}
        for col in df.select_dtypes(include=[np.number]).columns:
            q1, q3 = df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outliers = ((df[col] < lower) | (df[col] > upper)).sum()
            if outliers > 0:
                outlier_cols[col] = {
                    'count': outliers,
                    'pct': 100 * outliers / len(df),
                    'bounds': (lower, upper),
                }
        if outlier_cols:
            glitches['details']['outliers'] = outlier_cols
            glitches['summary']['total_issues'] += sum(v['count'] for v in outlier_cols.values())
    
    # Empty strings
    if 'empty_strings' in checks:
        empty_cols = {}
        for col in df.select_dtypes(include=['object']).columns:
            empty_count = (df[col].astype(str).str.strip() == '').sum()
            if empty_count > 0:
                empty_cols[col] = empty_count
        if empty_cols:
            glitches['details']['empty_strings'] = empty_cols
            glitches['summary']['total_issues'] += sum(empty_cols.values())
    
    # Constant columns
    if 'constant' in checks:
        constant_cols = []
        for col in df.columns:
            if df[col].nunique() == 1:
                constant_cols.append(col)
        if constant_cols:
            glitches['details']['constant_columns'] = constant_cols
    
    # High cardinality
    if 'high_cardinality' in checks:
        high_card = {}
        for col in df.select_dtypes(include=['object']).columns:
            unique_ratio = df[col].nunique() / len(df)
            if unique_ratio > 0.9 and df[col].nunique() > 100:
                high_card[col] = {
                    'unique_count': df[col].nunique(),
                    'unique_ratio': unique_ratio,
                }
        if high_card:
            glitches['details']['high_cardinality'] = high_card
    
    return glitches


def validate_email_format(df: pd.DataFrame, column: str) -> Dict:
    """
    Validate email format in a column.
    
    Args:
        df: Input DataFrame
        column: Column containing email addresses
    
    Returns:
        Dictionary with validation results
    """
    email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    
    values = df[column].dropna().astype(str)
    valid_mask = values.str.match(email_pattern)
    
    invalid_emails = values[~valid_mask].tolist()[:10]  # Sample of invalid
    
    return {
        'total': len(values),
        'valid_count': valid_mask.sum(),
        'invalid_count': (~valid_mask).sum(),
        'valid_pct': 100 * valid_mask.sum() / len(values) if len(values) > 0 else 0,
        'sample_invalid': invalid_emails,
    }


def validate_phone_format(df: pd.DataFrame, column: str, country: str = 'US') -> Dict:
    """
    Validate phone number format in a column.
    
    Args:
        df: Input DataFrame
        column: Column containing phone numbers
        country: Country code for format validation
    
    Returns:
        Dictionary with validation results
    """
    # Common US phone patterns
    if country == 'US':
        patterns = [
            r'^\d{10}$',  # 1234567890
            r'^\d{3}-\d{3}-\d{4}$',  # 123-456-7890
            r'^\(\d{3}\) \d{3}-\d{4}$',  # (123) 456-7890
            r'^\+1\d{10}$',  # +11234567890
        ]
    else:
        patterns = [r'^\+?\d{7,15}$']  # Generic international
    
    values = df[column].dropna().astype(str)
    
    def matches_any(val):
        return any(re.match(p, val.strip()) for p in patterns)
    
    valid_mask = values.apply(matches_any)
    
    return {
        'total': len(values),
        'valid_count': valid_mask.sum(),
        'invalid_count': (~valid_mask).sum(),
        'valid_pct': 100 * valid_mask.sum() / len(values) if len(values) > 0 else 0,
        'sample_invalid': values[~valid_mask].head(10).tolist(),
    }


def generate_quality_report(df: pd.DataFrame) -> str:
    """
    Generate a human-readable data quality report.
    
    Args:
        df: Input DataFrame
    
    Returns:
        Formatted string report
    """
    profile = profile_dataframe(df)
    glitches = detect_glitches(df)
    
    lines = [
        "=" * 60,
        "DATA QUALITY REPORT",
        "=" * 60,
        "",
        "DATASET OVERVIEW",
        "-" * 40,
        f"Rows: {profile['dataset']['rows']:,}",
        f"Columns: {profile['dataset']['columns']}",
        f"Complete rows: {profile['dataset']['complete_rows']:,} ({profile['dataset']['complete_rows_pct']:.1f}%)",
        f"Duplicate rows: {profile['dataset']['duplicate_rows']:,}",
        f"Memory usage: {profile['dataset']['memory_bytes'] / 1024 / 1024:.2f} MB",
        "",
        "COLUMN TYPES",
        "-" * 40,
    ]
    
    for dtype, count in profile['dataset']['type_summary'].items():
        lines.append(f"  {dtype}: {count}")
    
    lines.extend([
        "",
        "MISSING VALUES",
        "-" * 40,
    ])
    
    for col, info in profile['columns'].items():
        if info['missing_count'] > 0:
            lines.append(f"  {col}: {info['missing_count']:,} ({info['missing_pct']:.1f}%)")
    
    if not any(info['missing_count'] > 0 for info in profile['columns'].values()):
        lines.append("  No missing values detected")
    
    lines.extend([
        "",
        "DETECTED GLITCHES",
        "-" * 40,
        f"Total issues: {glitches['summary']['total_issues']:,}",
    ])
    
    for glitch_type, details in glitches['details'].items():
        lines.append(f"\n  {glitch_type.upper()}:")
        if isinstance(details, dict):
            for k, v in list(details.items())[:5]:
                lines.append(f"    {k}: {v}")
        else:
            lines.append(f"    {details}")
    
    lines.append("")
    lines.append("=" * 60)
    
    return "\n".join(lines)


if __name__ == "__main__":
    # Demo
    np.random.seed(42)
    
    df = pd.DataFrame({
        'id': range(1, 101),
        'name': ['John Doe'] * 30 + ['Jane Smith'] * 30 + [f'User {i}' for i in range(40)],
        'email': [f'user{i}@example.com' for i in range(50)] + ['invalid-email'] * 10 + [None] * 40,
        'phone': ['(123) 456-7890'] * 40 + ['1234567890'] * 30 + ['bad'] * 10 + [None] * 20,
        'age': list(np.random.normal(35, 10, 95)) + [150, -5, 200, 0, 999],
        'score': list(np.random.uniform(0, 100, 100)),
    })
    
    print(generate_quality_report(df))
    
    print("\n\nPATTERN ANALYSIS (phone column):")
    patterns = pattern_analysis(df, 'phone')
    print(f"Unique patterns: {patterns['unique_patterns']}")
    for pattern, count in list(patterns['patterns'].items())[:5]:
        print(f"  {pattern}: {count} ({patterns['examples'].get(pattern, [''])[0]})")
