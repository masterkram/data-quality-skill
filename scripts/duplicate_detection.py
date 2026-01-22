"""
Duplicate detection and entity resolution.

Entity resolution identifies records referring to the same real-world entity.
This is challenging because duplicates often have variations (typos, 
abbreviations, different formats).

Process:
1. Blocking - Reduce comparison space from O(n²)
2. Matching - Compare record pairs using similarity metrics
3. Clustering - Group matching pairs into entity clusters
4. Merging - Create single representative record per entity

Functions:
- sorted_neighborhood_blocking: SNB method for efficient blocking
- find_duplicates: Fuzzy matching with configurable similarity
- cluster_duplicates: Transitive closure clustering
- merge_records: Record fusion strategies
- talburt_wang_index: Evaluate clustering quality
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple, Set, Callable
from collections import defaultdict
import sys
import os

# Import similarity metrics from sibling module
sys.path.insert(0, os.path.dirname(__file__))
from similarity_metrics import (
    jaccard_similarity,
    levenshtein_similarity,
    jaro_winkler_similarity,
)


def create_blocking_key(row: pd.Series, columns: List[str], method: str = 'first_chars') -> str:
    """
    Create a blocking key for a record.
    
    Args:
        row: DataFrame row
        columns: Columns to use for key
        method: 'first_chars' (first 3 chars) or 'soundex' (phonetic)
    
    Returns:
        Blocking key string
    """
    parts = []
    for col in columns:
        val = str(row.get(col, '')).lower().strip()
        if method == 'first_chars':
            parts.append(val[:3] if val else '')
        else:
            parts.append(val[:3] if val else '')
    return '|'.join(parts)


def sorted_neighborhood_blocking(
    df: pd.DataFrame, 
    key_columns: List[str],
    window_size: int = 3
) -> List[Tuple[int, int]]:
    """
    Sorted Neighborhood Method for blocking.
    
    Sorts records by a key and only compares records within a sliding window.
    Reduces O(n²) comparisons to O(n * window_size).
    
    Args:
        df: Input DataFrame
        key_columns: Columns to create sorting key from
        window_size: Size of comparison window (default 3)
    
    Returns:
        List of (index1, index2) pairs to compare
    
    Example:
        >>> pairs = sorted_neighborhood_blocking(df, ['last_name', 'city'], window=5)
        >>> # Now only compare these pairs instead of all n*(n-1)/2
    """
    # Create sorting key
    df_sorted = df.copy()
    df_sorted['_sort_key'] = df_sorted.apply(
        lambda row: create_blocking_key(row, key_columns), axis=1
    )
    df_sorted = df_sorted.sort_values('_sort_key')
    
    # Generate pairs within window
    indices = df_sorted.index.tolist()
    pairs = []
    
    for i in range(len(indices)):
        for j in range(i + 1, min(i + window_size, len(indices))):
            pairs.append((indices[i], indices[j]))
    
    return pairs


def standard_blocking(
    df: pd.DataFrame,
    key_columns: List[str]
) -> Dict[str, List[int]]:
    """
    Standard blocking - group records by exact blocking key.
    
    Args:
        df: Input DataFrame
        key_columns: Columns to create blocking key
    
    Returns:
        Dictionary mapping blocking key to list of row indices
    """
    blocks = defaultdict(list)
    
    for idx, row in df.iterrows():
        key = create_blocking_key(row, key_columns)
        blocks[key].append(idx)
    
    return dict(blocks)


def calculate_similarity(
    row1: pd.Series, 
    row2: pd.Series, 
    columns: List[str],
    weights: Optional[Dict[str, float]] = None,
    similarity_func: Callable = jaro_winkler_similarity
) -> float:
    """
    Calculate overall similarity between two records.
    
    Args:
        row1, row2: DataFrame rows to compare
        columns: Columns to compare
        weights: Optional column weights (default: equal weights)
        similarity_func: Similarity function to use
    
    Returns:
        Weighted average similarity score (0-1)
    """
    if weights is None:
        weights = {col: 1.0 for col in columns}
    
    total_weight = sum(weights.get(col, 1.0) for col in columns)
    weighted_sum = 0.0
    
    for col in columns:
        val1 = str(row1.get(col, '')).strip()
        val2 = str(row2.get(col, '')).strip()
        
        if not val1 and not val2:
            sim = 1.0  # Both empty = match
        elif not val1 or not val2:
            sim = 0.0  # One empty = no match
        else:
            sim = similarity_func(val1, val2)
        
        weighted_sum += sim * weights.get(col, 1.0)
    
    return weighted_sum / total_weight if total_weight > 0 else 0.0


def find_duplicates(
    df: pd.DataFrame,
    columns: List[str],
    threshold: float = 0.8,
    blocking_columns: Optional[List[str]] = None,
    window_size: int = 5,
    weights: Optional[Dict[str, float]] = None
) -> List[Dict]:
    """
    Find potential duplicate record pairs.
    
    Args:
        df: Input DataFrame
        columns: Columns to compare for similarity
        threshold: Minimum similarity to consider a match (0-1)
        blocking_columns: Columns for blocking (default: same as columns)
        window_size: SNB window size
        weights: Column weights for similarity calculation
    
    Returns:
        List of match dictionaries with indices and similarity scores
    
    Example:
        >>> matches = find_duplicates(df, ['name', 'address'], threshold=0.85)
        >>> for m in matches:
        ...     print(f"Rows {m['idx1']} and {m['idx2']}: {m['similarity']:.2f}")
    """
    if blocking_columns is None:
        blocking_columns = columns[:2] if len(columns) > 1 else columns
    
    # Get candidate pairs via blocking
    pairs = sorted_neighborhood_blocking(df, blocking_columns, window_size)
    
    matches = []
    
    for idx1, idx2 in pairs:
        row1 = df.loc[idx1]
        row2 = df.loc[idx2]
        
        sim = calculate_similarity(row1, row2, columns, weights)
        
        if sim >= threshold:
            matches.append({
                'idx1': idx1,
                'idx2': idx2,
                'similarity': sim,
                'row1': row1.to_dict(),
                'row2': row2.to_dict(),
            })
    
    return sorted(matches, key=lambda x: x['similarity'], reverse=True)


def cluster_duplicates(matches: List[Dict]) -> List[Set[int]]:
    """
    Cluster matching pairs into entity groups using transitive closure.
    
    If A matches B and B matches C, then {A, B, C} form a cluster.
    
    Args:
        matches: List of match dictionaries from find_duplicates
    
    Returns:
        List of sets, each set containing indices of duplicate records
    
    Example:
        >>> matches = find_duplicates(df, ['name'])
        >>> clusters = cluster_duplicates(matches)
        >>> for i, cluster in enumerate(clusters):
        ...     print(f"Entity {i}: records {cluster}")
    """
    # Build adjacency list
    graph = defaultdict(set)
    all_nodes = set()
    
    for match in matches:
        idx1, idx2 = match['idx1'], match['idx2']
        graph[idx1].add(idx2)
        graph[idx2].add(idx1)
        all_nodes.add(idx1)
        all_nodes.add(idx2)
    
    # Find connected components using BFS
    visited = set()
    clusters = []
    
    for start_node in all_nodes:
        if start_node in visited:
            continue
        
        cluster = set()
        queue = [start_node]
        
        while queue:
            node = queue.pop(0)
            if node in visited:
                continue
            
            visited.add(node)
            cluster.add(node)
            
            for neighbor in graph[node]:
                if neighbor not in visited:
                    queue.append(neighbor)
        
        if cluster:
            clusters.append(cluster)
    
    return clusters


def merge_records(
    df: pd.DataFrame,
    cluster: Set[int],
    strategy: str = 'most_complete',
    columns: Optional[List[str]] = None
) -> pd.Series:
    """
    Merge duplicate records into a single representative record.
    
    Strategies:
    - 'most_complete': Keep record with fewest missing values
    - 'first': Keep first record
    - 'last': Keep last record
    - 'combine': Take non-null values from all records
    
    Args:
        df: Input DataFrame
        cluster: Set of indices belonging to same entity
        strategy: Merge strategy
        columns: Columns to consider (default: all)
    
    Returns:
        Single merged record (Series)
    """
    cluster_records = df.loc[list(cluster)]
    
    if columns is None:
        columns = df.columns.tolist()
    
    if strategy == 'most_complete':
        # Count non-null values per row
        completeness = cluster_records[columns].notna().sum(axis=1)
        best_idx = completeness.idxmax()
        return df.loc[best_idx]
    
    elif strategy == 'first':
        return df.loc[min(cluster)]
    
    elif strategy == 'last':
        return df.loc[max(cluster)]
    
    elif strategy == 'combine':
        # Take first non-null value for each column
        merged = {}
        for col in columns:
            for idx in cluster:
                val = df.loc[idx, col]
                if pd.notna(val):
                    merged[col] = val
                    break
            else:
                merged[col] = np.nan
        return pd.Series(merged)
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def deduplicate(
    df: pd.DataFrame,
    columns: List[str],
    threshold: float = 0.8,
    merge_strategy: str = 'most_complete',
    **kwargs
) -> Tuple[pd.DataFrame, Dict]:
    """
    Complete deduplication pipeline: find, cluster, merge.
    
    Args:
        df: Input DataFrame
        columns: Columns to compare
        threshold: Similarity threshold
        merge_strategy: How to merge duplicates
        **kwargs: Additional arguments for find_duplicates
    
    Returns:
        Tuple of (deduplicated DataFrame, summary dict)
    """
    # Find duplicates
    matches = find_duplicates(df, columns, threshold, **kwargs)
    
    # Cluster
    clusters = cluster_duplicates(matches)
    
    # Track which rows to keep/remove
    rows_to_remove = set()
    merged_records = []
    
    for cluster in clusters:
        merged = merge_records(df, cluster, merge_strategy, columns)
        merged_records.append(merged)
        rows_to_remove.update(cluster)
    
    # Build result: non-duplicate rows + merged records
    non_dup_mask = ~df.index.isin(rows_to_remove)
    result = df[non_dup_mask].copy()
    
    if merged_records:
        merged_df = pd.DataFrame(merged_records)
        result = pd.concat([result, merged_df], ignore_index=True)
    
    summary = {
        'original_rows': len(df),
        'duplicate_pairs_found': len(matches),
        'clusters_found': len(clusters),
        'rows_merged': len(rows_to_remove),
        'final_rows': len(result),
        'reduction_pct': 100 * (len(df) - len(result)) / len(df) if len(df) > 0 else 0,
    }
    
    return result, summary


def talburt_wang_index(true_clusters: List[Set], predicted_clusters: List[Set]) -> float:
    """
    Calculate Talburt-Wang Index for evaluating clustering quality.
    
    TWI = sqrt(|T| * |X|) / |V|
    
    where T = true clusters, X = predicted clusters, V = intersection clusters
    
    Args:
        true_clusters: Ground truth entity clusters
        predicted_clusters: Predicted clusters from algorithm
    
    Returns:
        TWI score (1.0 = perfect, lower = worse)
    """
    # Calculate V: non-empty intersections
    v_count = 0
    
    for t in true_clusters:
        for x in predicted_clusters:
            if t & x:  # Non-empty intersection
                v_count += 1
    
    if v_count == 0:
        return 0.0
    
    return np.sqrt(len(true_clusters) * len(predicted_clusters)) / v_count


def calculate_precision_recall(
    true_pairs: Set[Tuple[int, int]], 
    predicted_pairs: Set[Tuple[int, int]]
) -> Dict[str, float]:
    """
    Calculate precision and recall for duplicate detection.
    
    Args:
        true_pairs: Ground truth duplicate pairs
        predicted_pairs: Predicted duplicate pairs
    
    Returns:
        Dictionary with precision, recall, and F1 score
    """
    # Normalize pairs (ensure smaller index first)
    true_pairs = {(min(a, b), max(a, b)) for a, b in true_pairs}
    predicted_pairs = {(min(a, b), max(a, b)) for a, b in predicted_pairs}
    
    true_positives = len(true_pairs & predicted_pairs)
    
    precision = true_positives / len(predicted_pairs) if predicted_pairs else 0.0
    recall = true_positives / len(true_pairs) if true_pairs else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'true_positives': true_positives,
        'false_positives': len(predicted_pairs) - true_positives,
        'false_negatives': len(true_pairs) - true_positives,
    }


if __name__ == "__main__":
    # Demo with sample data
    df = pd.DataFrame({
        'id': [1, 2, 3, 4, 5, 6],
        'name': ['John Smith', 'Jon Smith', 'Jane Doe', 'John Smyth', 'Jane D.', 'Bob Wilson'],
        'email': ['john@email.com', 'john@email.com', 'jane@email.com', 'johns@email.com', 'jane@email.com', 'bob@email.com'],
        'city': ['New York', 'New York', 'Boston', 'New York', 'Boston', 'Chicago'],
    })
    
    print("Original Data:")
    print(df)
    
    print("\n\nFinding duplicates (threshold=0.7):")
    matches = find_duplicates(df, ['name', 'email'], threshold=0.7, window_size=6)
    for m in matches:
        print(f"  Rows {m['idx1']} & {m['idx2']}: similarity={m['similarity']:.3f}")
        print(f"    {m['row1']['name']} <-> {m['row2']['name']}")
    
    print("\n\nClustering duplicates:")
    clusters = cluster_duplicates(matches)
    for i, cluster in enumerate(clusters):
        print(f"  Entity {i}: rows {cluster}")
    
    print("\n\nDeduplication:")
    df_dedup, summary = deduplicate(df, ['name', 'email'], threshold=0.7, window_size=6)
    print(f"  Original rows: {summary['original_rows']}")
    print(f"  Final rows: {summary['final_rows']}")
    print(f"  Reduction: {summary['reduction_pct']:.1f}%")
    print("\nDeduplicated data:")
    print(df_dedup)
