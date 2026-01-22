"""
Missing data analysis and imputation methods.

Missing Data Mechanisms:
- MCAR (Missing Completely At Random): No relationship between missingness and any values
- MAR (Missing At Random): Missingness related to observed data but not missing values
- MNAR (Missing Not At Random): Missingness related to the missing values themselves

Functions:
- analyze_missing: Profile missing data patterns
- test_mcar: Statistical test for MCAR assumption
- impute_mean/median/mode: Simple imputation methods
- impute_regression: Model-based imputation
- listwise_deletion/pairwise_deletion: Deletion strategies
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple, Union
from collections import Counter


def analyze_missing(df: pd.DataFrame) -> Dict:
    """
    Comprehensive missing data analysis.
    
    Args:
        df: Input DataFrame
    
    Returns:
        Dictionary with missing data profile:
        - summary: Per-column missing counts and percentages
        - patterns: Common missing value patterns
        - correlations: Which columns tend to be missing together
        - recommendations: Suggested handling strategies
    """
    n_rows = len(df)
    
    # Per-column summary
    missing_counts = df.isnull().sum()
    missing_pct = 100 * missing_counts / n_rows
    
    column_summary = pd.DataFrame({
        'missing_count': missing_counts,
        'missing_pct': missing_pct,
        'dtype': df.dtypes,
    }).sort_values('missing_pct', ascending=False)
    
    # Missing patterns (which combinations of columns are missing together)
    missing_matrix = df.isnull()
    pattern_strings = missing_matrix.apply(
        lambda row: '|'.join(df.columns[row].tolist()) if row.any() else 'complete',
        axis=1
    )
    pattern_counts = Counter(pattern_strings)
    
    # Correlation between missing indicators
    if missing_matrix.sum().sum() > 0:
        # Only include columns with at least some missing
        cols_with_missing = missing_counts[missing_counts > 0].index.tolist()
        if len(cols_with_missing) > 1:
            missing_corr = missing_matrix[cols_with_missing].corr()
        else:
            missing_corr = None
    else:
        missing_corr = None
    
    # Generate recommendations
    recommendations = {}
    for col in df.columns:
        pct = missing_pct[col]
        if pct == 0:
            recommendations[col] = 'No missing values'
        elif pct < 5:
            recommendations[col] = 'Low missingness - consider mean/median imputation or listwise deletion'
        elif pct < 20:
            recommendations[col] = 'Moderate missingness - consider regression imputation or multiple imputation'
        elif pct < 50:
            recommendations[col] = 'High missingness - investigate cause, consider indicator method'
        else:
            recommendations[col] = 'Very high missingness - consider dropping column or specialized handling'
    
    return {
        'total_rows': n_rows,
        'complete_rows': (missing_matrix.sum(axis=1) == 0).sum(),
        'complete_pct': 100 * (missing_matrix.sum(axis=1) == 0).sum() / n_rows,
        'summary': column_summary,
        'patterns': dict(pattern_counts.most_common(20)),
        'missing_correlation': missing_corr,
        'recommendations': recommendations,
    }


def test_mcar(df: pd.DataFrame, column: str, test_columns: Optional[List[str]] = None) -> Dict:
    """
    Heuristic test for MCAR assumption.
    
    Compares distributions of other variables between rows where column 
    is missing vs. present. Significant differences suggest NOT MCAR.
    
    Args:
        df: Input DataFrame
        column: Column with missing values to test
        test_columns: Other columns to compare (default: all numeric)
    
    Returns:
        Dictionary with test results per column
    
    Note:
        This is a heuristic, not a formal statistical test. Use with caution.
        For formal testing, consider Little's MCAR test (requires scipy.stats).
    """
    if test_columns is None:
        test_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        test_columns = [c for c in test_columns if c != column]
    
    missing_mask = df[column].isnull()
    
    if missing_mask.sum() == 0 or missing_mask.sum() == len(df):
        return {'error': 'Column has no missing values or all missing'}
    
    results = {}
    
    for test_col in test_columns:
        if test_col not in df.columns:
            continue
            
        present_values = df.loc[~missing_mask, test_col].dropna()
        missing_values = df.loc[missing_mask, test_col].dropna()
        
        if len(present_values) < 2 or len(missing_values) < 2:
            continue
        
        # Compare means
        mean_diff = abs(present_values.mean() - missing_values.mean())
        pooled_std = np.sqrt((present_values.var() + missing_values.var()) / 2)
        effect_size = mean_diff / pooled_std if pooled_std > 0 else 0
        
        results[test_col] = {
            'mean_when_present': present_values.mean(),
            'mean_when_missing': missing_values.mean(),
            'effect_size': effect_size,
            'suggests_mcar': effect_size < 0.2,  # Small effect size
        }
    
    return results


def listwise_deletion(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Remove rows with any missing values.
    
    Args:
        df: Input DataFrame
        columns: Columns to check (default: all columns)
    
    Returns:
        DataFrame with complete cases only
    
    Warning:
        Only valid under MCAR assumption. Can introduce bias otherwise.
        Can significantly reduce sample size.
    """
    if columns is None:
        return df.dropna()
    return df.dropna(subset=columns)


def pairwise_deletion(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    For calculations involving specific columns, only remove rows 
    missing those specific columns.
    
    Args:
        df: Input DataFrame
        columns: Columns needed for the analysis
    
    Returns:
        DataFrame with rows having complete data for specified columns
    
    Note:
        Useful when different analyses need different variables.
        Preserves more data than listwise deletion.
    """
    return df.dropna(subset=columns)


def impute_mean(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Replace missing values with column mean.
    
    Args:
        df: Input DataFrame
        column: Column to impute
    
    Returns:
        DataFrame with imputed values
    
    Warning:
        - Underestimates variance
        - Distorts distribution shape
        - Can weaken correlations
        - Only for numeric columns
    """
    result = df.copy()
    mean_val = result[column].mean()
    result[column] = result[column].fillna(mean_val)
    return result


def impute_median(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Replace missing values with column median.
    
    Args:
        df: Input DataFrame
        column: Column to impute
    
    Returns:
        DataFrame with imputed values
    
    Note:
        More robust to outliers than mean imputation.
    """
    result = df.copy()
    median_val = result[column].median()
    result[column] = result[column].fillna(median_val)
    return result


def impute_mode(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Replace missing values with column mode (most frequent value).
    
    Args:
        df: Input DataFrame
        column: Column to impute
    
    Returns:
        DataFrame with imputed values
    
    Note:
        Appropriate for categorical variables.
    """
    result = df.copy()
    mode_val = result[column].mode()
    if len(mode_val) > 0:
        result[column] = result[column].fillna(mode_val.iloc[0])
    return result


def impute_constant(df: pd.DataFrame, column: str, value) -> pd.DataFrame:
    """
    Replace missing values with a constant value.
    
    Args:
        df: Input DataFrame
        column: Column to impute
        value: Value to fill missing entries
    
    Returns:
        DataFrame with imputed values
    """
    result = df.copy()
    result[column] = result[column].fillna(value)
    return result


def impute_forward_fill(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Forward fill missing values (LOCF - Last Observation Carried Forward).
    
    Args:
        df: Input DataFrame (should be sorted by time/sequence)
        column: Column to impute
    
    Returns:
        DataFrame with imputed values
    
    Note:
        Appropriate for time series data where values persist.
        Can overestimate precision and introduce bias.
    """
    result = df.copy()
    result[column] = result[column].ffill()
    return result


def impute_regression(
    df: pd.DataFrame, 
    target: str, 
    predictors: List[str],
    add_noise: bool = False
) -> pd.DataFrame:
    """
    Impute missing values using linear regression on other columns.
    
    Fits a regression model on complete cases and predicts missing values.
    
    Args:
        df: Input DataFrame
        target: Column to impute (must be numeric)
        predictors: Columns to use as predictors
        add_noise: If True, add random noise to predictions to preserve variance
    
    Returns:
        DataFrame with imputed values
    
    Note:
        More sophisticated than mean imputation.
        Preserves relationships between variables better.
        Requires complete data in predictor columns for rows to impute.
    """
    result = df.copy()
    
    # Get complete cases for training
    train_mask = result[target].notna() & result[predictors].notna().all(axis=1)
    predict_mask = result[target].isna() & result[predictors].notna().all(axis=1)
    
    if train_mask.sum() < 2 or predict_mask.sum() == 0:
        return result
    
    # Simple linear regression using normal equations
    X_train = result.loc[train_mask, predictors].values
    y_train = result.loc[train_mask, target].values
    
    # Add intercept
    X_train = np.column_stack([np.ones(len(X_train)), X_train])
    
    # Solve normal equations: beta = (X'X)^-1 X'y
    try:
        beta = np.linalg.lstsq(X_train, y_train, rcond=None)[0]
    except np.linalg.LinAlgError:
        return result
    
    # Predict missing values
    X_predict = result.loc[predict_mask, predictors].values
    X_predict = np.column_stack([np.ones(len(X_predict)), X_predict])
    predictions = X_predict @ beta
    
    if add_noise:
        # Add noise based on residual variance
        residuals = y_train - X_train @ beta
        noise_std = residuals.std()
        predictions += np.random.normal(0, noise_std, len(predictions))
    
    result.loc[predict_mask, target] = predictions
    
    return result


def add_missing_indicator(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Add a binary indicator column for missingness.
    
    Useful for ML models where missingness itself may be informative.
    
    Args:
        df: Input DataFrame
        column: Column to create indicator for
    
    Returns:
        DataFrame with new indicator column '{column}_missing'
    """
    result = df.copy()
    result[f'{column}_missing'] = df[column].isnull().astype(int)
    return result


def get_imputation_summary(original: pd.DataFrame, imputed: pd.DataFrame, column: str) -> Dict:
    """
    Compare statistics before and after imputation.
    
    Args:
        original: Original DataFrame
        imputed: Imputed DataFrame
        column: Column that was imputed
    
    Returns:
        Dictionary comparing statistics
    """
    orig_vals = original[column].dropna()
    imp_vals = imputed[column]
    
    return {
        'original_count': len(orig_vals),
        'imputed_count': len(imp_vals),
        'values_imputed': original[column].isnull().sum(),
        'original_mean': orig_vals.mean(),
        'imputed_mean': imp_vals.mean(),
        'mean_change_pct': 100 * (imp_vals.mean() - orig_vals.mean()) / orig_vals.mean() if orig_vals.mean() != 0 else 0,
        'original_std': orig_vals.std(),
        'imputed_std': imp_vals.std(),
        'std_change_pct': 100 * (imp_vals.std() - orig_vals.std()) / orig_vals.std() if orig_vals.std() != 0 else 0,
    }


if __name__ == "__main__":
    # Demo
    np.random.seed(42)
    
    # Create sample data with missing values
    n = 100
    df = pd.DataFrame({
        'age': np.random.normal(40, 15, n),
        'income': np.random.normal(50000, 20000, n),
        'score': np.random.normal(75, 10, n),
    })
    
    # Introduce missing values
    df.loc[np.random.choice(n, 10, replace=False), 'age'] = np.nan
    df.loc[np.random.choice(n, 15, replace=False), 'income'] = np.nan
    df.loc[np.random.choice(n, 5, replace=False), 'score'] = np.nan
    
    print("Missing Data Analysis:")
    analysis = analyze_missing(df)
    print(f"Complete rows: {analysis['complete_rows']} ({analysis['complete_pct']:.1f}%)")
    print("\nColumn Summary:")
    print(analysis['summary'])
    print("\nRecommendations:")
    for col, rec in analysis['recommendations'].items():
        print(f"  {col}: {rec}")
    
    print("\n\nImputation Example (mean):")
    df_imputed = impute_mean(df.copy(), 'age')
    summary = get_imputation_summary(df, df_imputed, 'age')
    print(f"  Values imputed: {summary['values_imputed']}")
    print(f"  Mean change: {summary['mean_change_pct']:.2f}%")
    print(f"  Std change: {summary['std_change_pct']:.2f}%")
