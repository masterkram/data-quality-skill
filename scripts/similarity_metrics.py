"""
Similarity metrics for entity resolution and duplicate detection.

Functions:
- jaccard_similarity: Set-based comparison (good for tokenized strings)
- levenshtein_similarity: Edit distance (good for typos)
- jaro_winkler_similarity: Character matching with prefix bonus (good for names)
- qgram_similarity: N-gram based comparison (good for fuzzy matching)
"""

from typing import Set


def _tokenize(s: str) -> Set[str]:
    """Convert string to set of characters (or tokens)."""
    return set(s.lower())


def jaccard_similarity(s1: str, s2: str, tokenize: bool = True) -> float:
    """
    Compute Jaccard similarity between two strings.
    
    Jaccard(A, B) = |A ∩ B| / |A ∪ B|
    
    Args:
        s1: First string
        s2: Second string
        tokenize: If True, compare character sets. If False, compare word sets.
    
    Returns:
        Similarity score between 0 and 1
    
    Example:
        >>> jaccard_similarity("John Doe", "Sean Doe")
        0.5
    """
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    
    if tokenize:
        set1 = _tokenize(s1)
        set2 = _tokenize(s2)
    else:
        set1 = set(s1.lower().split())
        set2 = set(s2.lower().split())
    
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    
    return intersection / union if union > 0 else 0.0


def levenshtein_distance(s1: str, s2: str) -> int:
    """
    Compute Levenshtein (edit) distance between two strings.
    
    Returns minimum number of single-character edits (insertions, deletions, 
    substitutions) required to transform s1 into s2.
    
    Args:
        s1: First string
        s2: Second string
    
    Returns:
        Number of edits required
    """
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    
    if len(s2) == 0:
        return len(s1)
    
    prev_row = range(len(s2) + 1)
    
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row
    
    return prev_row[-1]


def levenshtein_similarity(s1: str, s2: str) -> float:
    """
    Compute normalized Levenshtein similarity.
    
    Similarity = 1 - (distance / max(len(s1), len(s2)))
    
    Args:
        s1: First string
        s2: Second string
    
    Returns:
        Similarity score between 0 and 1
    
    Example:
        >>> levenshtein_similarity("JIM", "JAMES")
        0.4  # 3 edits / 5 max length = 0.6 distance, 1 - 0.6 = 0.4
    """
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    
    distance = levenshtein_distance(s1.lower(), s2.lower())
    max_len = max(len(s1), len(s2))
    
    return 1.0 - (distance / max_len)


def jaro_similarity(s1: str, s2: str) -> float:
    """
    Compute Jaro similarity between two strings.
    
    J(s1, s2) = (1/3) * (m/|s1| + m/|s2| + (m-t)/m)
    
    where m = matching characters, t = transpositions
    
    Args:
        s1: First string
        s2: Second string
    
    Returns:
        Similarity score between 0 and 1
    """
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    
    s1, s2 = s1.lower(), s2.lower()
    
    len1, len2 = len(s1), len(s2)
    match_distance = max(len1, len2) // 2 - 1
    match_distance = max(0, match_distance)
    
    s1_matches = [False] * len1
    s2_matches = [False] * len2
    
    matches = 0
    transpositions = 0
    
    # Find matches
    for i in range(len1):
        start = max(0, i - match_distance)
        end = min(i + match_distance + 1, len2)
        
        for j in range(start, end):
            if s2_matches[j] or s1[i] != s2[j]:
                continue
            s1_matches[i] = True
            s2_matches[j] = True
            matches += 1
            break
    
    if matches == 0:
        return 0.0
    
    # Count transpositions
    k = 0
    for i in range(len1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1
    
    transpositions //= 2
    
    return (matches / len1 + matches / len2 + 
            (matches - transpositions) / matches) / 3


def jaro_winkler_similarity(s1: str, s2: str, prefix_weight: float = 0.1) -> float:
    """
    Compute Jaro-Winkler similarity between two strings.
    
    Adds a prefix bonus to Jaro similarity for strings that match from the start.
    W(s1, s2) = J(s1, s2) + (prefix_len * prefix_weight * (1 - J(s1, s2)))
    
    Args:
        s1: First string
        s2: Second string
        prefix_weight: Scaling factor for common prefix (default 0.1, max 0.25)
    
    Returns:
        Similarity score between 0 and 1
    
    Example:
        >>> jaro_winkler_similarity("Shakler", "shakel")
        0.938  # Higher than Jaro due to common prefix "sha"
    """
    jaro = jaro_similarity(s1, s2)
    
    # Find common prefix (up to 4 characters)
    s1_lower, s2_lower = s1.lower(), s2.lower()
    prefix_len = 0
    for i in range(min(len(s1), len(s2), 4)):
        if s1_lower[i] == s2_lower[i]:
            prefix_len += 1
        else:
            break
    
    return jaro + (prefix_len * prefix_weight * (1 - jaro))


def qgram_similarity(s1: str, s2: str, q: int = 3) -> float:
    """
    Compute Q-gram (n-gram) similarity between two strings.
    
    Creates substrings of length q and compares using Jaccard.
    
    Args:
        s1: First string
        s2: Second string
        q: Length of substrings (default 3 for trigrams)
    
    Returns:
        Similarity score between 0 and 1
    
    Example:
        >>> qgram_similarity("John Doe", "Jon Doe", q=2)
        # Compares bigrams: {"Jo", "oh", "hn", ...} vs {"Jo", "on", "n ", ...}
    """
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    
    s1, s2 = s1.lower(), s2.lower()
    
    # Pad strings for edge characters
    s1_padded = " " * (q - 1) + s1 + " " * (q - 1)
    s2_padded = " " * (q - 1) + s2 + " " * (q - 1)
    
    # Generate q-grams
    qgrams1 = set(s1_padded[i:i+q] for i in range(len(s1_padded) - q + 1))
    qgrams2 = set(s2_padded[i:i+q] for i in range(len(s2_padded) - q + 1))
    
    intersection = len(qgrams1 & qgrams2)
    union = len(qgrams1 | qgrams2)
    
    return intersection / union if union > 0 else 0.0


def compare_all(s1: str, s2: str) -> dict:
    """
    Compare two strings using all similarity metrics.
    
    Args:
        s1: First string
        s2: Second string
    
    Returns:
        Dictionary with all similarity scores
    """
    return {
        "jaccard": jaccard_similarity(s1, s2),
        "levenshtein": levenshtein_similarity(s1, s2),
        "jaro": jaro_similarity(s1, s2),
        "jaro_winkler": jaro_winkler_similarity(s1, s2),
        "qgram_2": qgram_similarity(s1, s2, q=2),
        "qgram_3": qgram_similarity(s1, s2, q=3),
    }


if __name__ == "__main__":
    # Demo
    pairs = [
        ("John Doe", "Sean Doe"),
        ("JIM", "JAMES"),
        ("Shakler", "shakel"),
        ("Robert", "Rupert"),
    ]
    
    for s1, s2 in pairs:
        print(f"\nComparing '{s1}' vs '{s2}':")
        scores = compare_all(s1, s2)
        for metric, score in scores.items():
            print(f"  {metric}: {score:.3f}")
