"""
Constraint validation for data quality.

Constraints are rules that should hold in your data:
- Functional Dependencies (FD): X -> Y means X uniquely determines Y
- Referential Integrity: Foreign key relationships between tables
- Uniqueness: Column(s) should have unique values
- Domain Constraints: Values must be within allowed set/range

Functions:
- check_functional_dependency: Validate FDs
- check_referential_integrity: Validate foreign keys
- check_uniqueness: Validate uniqueness constraints
- check_domain_constraint: Validate value domains
- validate_constraints: Batch validation
- find_violations: Get rows that violate constraints
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple, Any, Set
from collections import defaultdict


def check_functional_dependency(
    df: pd.DataFrame,
    determinant: List[str],
    dependent: List[str]
) -> Dict:
    """
    Check if functional dependency X -> Y holds.
    
    FD X -> Y means: for any two rows with same X values, Y values must also match.
    
    Args:
        df: Input DataFrame
        determinant: X columns (left side of FD)
        dependent: Y columns (right side of FD)
    
    Returns:
        Dictionary with FD validation results:
        - holds: Boolean, whether FD holds perfectly
        - violation_count: Number of violations
        - violations: Sample of violating records
    
    Example:
        >>> # Check if student_id -> name holds
        >>> check_functional_dependency(df, ['student_id'], ['name'])
    """
    # Group by determinant and check if dependent values are unique
    grouped = df.groupby(determinant, dropna=False)
    
    violations = []
    violation_count = 0
    
    for name, group in grouped:
        if len(group) > 1:
            # Check if all dependent values are the same
            for dep_col in dependent:
                unique_vals = group[dep_col].dropna().unique()
                if len(unique_vals) > 1:
                    violation_count += len(group) - 1
                    if len(violations) < 10:  # Keep sample
                        violations.append({
                            'determinant_value': name,
                            'dependent_column': dep_col,
                            'conflicting_values': unique_vals.tolist()[:5],
                            'row_indices': group.index.tolist()[:5],
                        })
    
    return {
        'fd': f"{determinant} -> {dependent}",
        'holds': violation_count == 0,
        'violation_count': violation_count,
        'violation_pct': 100 * violation_count / len(df) if len(df) > 0 else 0,
        'violations': violations,
    }


def check_referential_integrity(
    df_child: pd.DataFrame,
    child_column: str,
    df_parent: pd.DataFrame,
    parent_column: str
) -> Dict:
    """
    Check referential integrity (foreign key constraint).
    
    Every value in child_column should exist in parent_column.
    
    Args:
        df_child: Child table (with foreign key)
        child_column: Foreign key column
        df_parent: Parent table (with primary key)
        parent_column: Primary key column
    
    Returns:
        Dictionary with RI validation results
    
    Example:
        >>> # Check that all enrollments reference valid students
        >>> check_referential_integrity(
        ...     enrollments, 'student_id',
        ...     students, 'id'
        ... )
    """
    parent_values = set(df_parent[parent_column].dropna())
    child_values = df_child[child_column].dropna()
    
    orphans = child_values[~child_values.isin(parent_values)]
    
    return {
        'constraint': f"{child_column} references {parent_column}",
        'holds': len(orphans) == 0,
        'orphan_count': len(orphans),
        'orphan_pct': 100 * len(orphans) / len(df_child) if len(df_child) > 0 else 0,
        'orphan_values': orphans.unique().tolist()[:20],
        'orphan_indices': orphans.index.tolist()[:20],
    }


def check_uniqueness(
    df: pd.DataFrame,
    columns: List[str],
    include_nulls: bool = False
) -> Dict:
    """
    Check uniqueness constraint on column(s).
    
    Args:
        df: Input DataFrame
        columns: Column(s) that should be unique
        include_nulls: Whether to consider NULL values in uniqueness check
    
    Returns:
        Dictionary with uniqueness validation results
    
    Example:
        >>> # Check that email is unique
        >>> check_uniqueness(df, ['email'])
        >>> # Check composite key uniqueness
        >>> check_uniqueness(df, ['first_name', 'last_name', 'dob'])
    """
    if include_nulls:
        check_df = df[columns]
    else:
        check_df = df[columns].dropna(how='any')
    
    duplicates = check_df[check_df.duplicated(keep=False)]
    duplicate_count = len(duplicates) - len(check_df[check_df.duplicated(keep='first')])
    
    # Group duplicates
    duplicate_groups = []
    if len(duplicates) > 0:
        for name, group in duplicates.groupby(columns, dropna=False):
            if len(group) > 1:
                duplicate_groups.append({
                    'value': name if len(columns) == 1 else list(name),
                    'count': len(group),
                    'indices': group.index.tolist()[:5],
                })
    
    return {
        'columns': columns,
        'holds': duplicate_count == 0,
        'duplicate_count': duplicate_count,
        'duplicate_pct': 100 * duplicate_count / len(df) if len(df) > 0 else 0,
        'duplicate_groups': duplicate_groups[:10],
    }


def check_not_null(df: pd.DataFrame, columns: List[str]) -> Dict:
    """
    Check NOT NULL constraint on columns.
    
    Args:
        df: Input DataFrame
        columns: Columns that should not have NULL values
    
    Returns:
        Dictionary with NOT NULL validation results
    """
    results = {}
    total_violations = 0
    
    for col in columns:
        null_count = df[col].isnull().sum()
        results[col] = {
            'holds': null_count == 0,
            'null_count': null_count,
            'null_pct': 100 * null_count / len(df) if len(df) > 0 else 0,
            'null_indices': df[df[col].isnull()].index.tolist()[:20],
        }
        total_violations += null_count
    
    return {
        'constraint': 'NOT NULL',
        'columns': columns,
        'holds': total_violations == 0,
        'total_violations': total_violations,
        'column_results': results,
    }


def check_domain_constraint(
    df: pd.DataFrame,
    column: str,
    allowed_values: Optional[Set] = None,
    min_value: Optional[Any] = None,
    max_value: Optional[Any] = None,
    regex_pattern: Optional[str] = None
) -> Dict:
    """
    Check domain constraint on a column.
    
    Args:
        df: Input DataFrame
        column: Column to validate
        allowed_values: Set of allowed values (for categorical)
        min_value: Minimum allowed value (for numeric/date)
        max_value: Maximum allowed value (for numeric/date)
        regex_pattern: Pattern that values must match (for strings)
    
    Returns:
        Dictionary with domain validation results
    
    Example:
        >>> # Check status is valid
        >>> check_domain_constraint(df, 'status', allowed_values={'active', 'inactive', 'pending'})
        >>> # Check age is reasonable
        >>> check_domain_constraint(df, 'age', min_value=0, max_value=150)
    """
    values = df[column].dropna()
    violations = []
    violation_mask = pd.Series(False, index=values.index)
    
    if allowed_values is not None:
        invalid = ~values.isin(allowed_values)
        violation_mask |= invalid
        violations.extend([
            {'type': 'invalid_value', 'value': v, 'index': i}
            for i, v in zip(values[invalid].index[:10], values[invalid].head(10))
        ])
    
    if min_value is not None:
        below_min = values < min_value
        violation_mask |= below_min
        violations.extend([
            {'type': 'below_min', 'value': v, 'index': i}
            for i, v in zip(values[below_min].index[:10], values[below_min].head(10))
        ])
    
    if max_value is not None:
        above_max = values > max_value
        violation_mask |= above_max
        violations.extend([
            {'type': 'above_max', 'value': v, 'index': i}
            for i, v in zip(values[above_max].index[:10], values[above_max].head(10))
        ])
    
    if regex_pattern is not None:
        import re
        str_values = values.astype(str)
        no_match = ~str_values.str.match(regex_pattern)
        violation_mask |= no_match
        violations.extend([
            {'type': 'pattern_mismatch', 'value': v, 'index': i}
            for i, v in zip(values[no_match].index[:10], str_values[no_match].head(10))
        ])
    
    return {
        'column': column,
        'holds': violation_mask.sum() == 0,
        'violation_count': violation_mask.sum(),
        'violation_pct': 100 * violation_mask.sum() / len(df) if len(df) > 0 else 0,
        'violations': violations[:20],
    }


def check_conditional_dependency(
    df: pd.DataFrame,
    condition_columns: List[str],
    condition_values: Dict,
    determinant: List[str],
    dependent: List[str]
) -> Dict:
    """
    Check Conditional Functional Dependency (CFD).
    
    CFD: If condition holds, then FD X -> Y should hold.
    
    Args:
        df: Input DataFrame
        condition_columns: Columns for condition
        condition_values: Values that trigger the FD (e.g., {'country': 'UK'})
        determinant: X columns
        dependent: Y columns
    
    Returns:
        Dictionary with CFD validation results
    
    Example:
        >>> # For UK addresses, zip determines city
        >>> check_conditional_dependency(
        ...     df,
        ...     condition_columns=['country'],
        ...     condition_values={'country': 'UK'},
        ...     determinant=['zip'],
        ...     dependent=['city']
        ... )
    """
    # Filter to rows matching condition
    mask = pd.Series(True, index=df.index)
    for col, val in condition_values.items():
        mask &= (df[col] == val)
    
    df_filtered = df[mask]
    
    if len(df_filtered) == 0:
        return {
            'cfd': f"IF {condition_values} THEN {determinant} -> {dependent}",
            'applicable_rows': 0,
            'holds': True,
            'message': 'No rows match the condition',
        }
    
    # Check FD on filtered data
    fd_result = check_functional_dependency(df_filtered, determinant, dependent)
    
    return {
        'cfd': f"IF {condition_values} THEN {determinant} -> {dependent}",
        'applicable_rows': len(df_filtered),
        'holds': fd_result['holds'],
        'violation_count': fd_result['violation_count'],
        'violations': fd_result['violations'],
    }


def validate_constraints(
    df: pd.DataFrame,
    constraints: List[Dict]
) -> Dict:
    """
    Validate multiple constraints in batch.
    
    Args:
        df: Input DataFrame
        constraints: List of constraint definitions
    
    Constraint format:
        {
            'type': 'fd' | 'unique' | 'not_null' | 'domain' | 'referential',
            'name': 'optional constraint name',
            ...type-specific params...
        }
    
    Returns:
        Dictionary with all validation results
    
    Example:
        >>> constraints = [
        ...     {'type': 'unique', 'columns': ['id']},
        ...     {'type': 'not_null', 'columns': ['name', 'email']},
        ...     {'type': 'fd', 'determinant': ['id'], 'dependent': ['name']},
        ...     {'type': 'domain', 'column': 'age', 'min_value': 0, 'max_value': 150},
        ... ]
        >>> validate_constraints(df, constraints)
    """
    results = {
        'summary': {
            'total_constraints': len(constraints),
            'passed': 0,
            'failed': 0,
        },
        'constraints': []
    }
    
    for i, constraint in enumerate(constraints):
        c_type = constraint.get('type')
        c_name = constraint.get('name', f'constraint_{i}')
        
        try:
            if c_type == 'fd':
                result = check_functional_dependency(
                    df,
                    constraint['determinant'],
                    constraint['dependent']
                )
            elif c_type == 'unique':
                result = check_uniqueness(
                    df,
                    constraint['columns'],
                    constraint.get('include_nulls', False)
                )
            elif c_type == 'not_null':
                result = check_not_null(df, constraint['columns'])
            elif c_type == 'domain':
                result = check_domain_constraint(
                    df,
                    constraint['column'],
                    allowed_values=constraint.get('allowed_values'),
                    min_value=constraint.get('min_value'),
                    max_value=constraint.get('max_value'),
                    regex_pattern=constraint.get('regex_pattern')
                )
            elif c_type == 'cfd':
                result = check_conditional_dependency(
                    df,
                    constraint['condition_columns'],
                    constraint['condition_values'],
                    constraint['determinant'],
                    constraint['dependent']
                )
            else:
                result = {'error': f'Unknown constraint type: {c_type}'}
        except Exception as e:
            result = {'error': str(e)}
        
        result['name'] = c_name
        result['type'] = c_type
        results['constraints'].append(result)
        
        if result.get('holds', False):
            results['summary']['passed'] += 1
        else:
            results['summary']['failed'] += 1
    
    return results


def find_violations(
    df: pd.DataFrame,
    constraint_type: str,
    **constraint_params
) -> pd.DataFrame:
    """
    Get DataFrame of rows that violate a constraint.
    
    Args:
        df: Input DataFrame
        constraint_type: Type of constraint
        **constraint_params: Parameters for the constraint check
    
    Returns:
        DataFrame containing only violating rows
    """
    if constraint_type == 'fd':
        result = check_functional_dependency(
            df,
            constraint_params['determinant'],
            constraint_params['dependent']
        )
        violation_indices = []
        for v in result['violations']:
            violation_indices.extend(v['row_indices'])
        return df.loc[list(set(violation_indices))]
    
    elif constraint_type == 'unique':
        result = check_uniqueness(df, constraint_params['columns'])
        violation_indices = []
        for g in result['duplicate_groups']:
            violation_indices.extend(g['indices'])
        return df.loc[list(set(violation_indices))]
    
    elif constraint_type == 'not_null':
        columns = constraint_params['columns']
        mask = df[columns].isnull().any(axis=1)
        return df[mask]
    
    elif constraint_type == 'domain':
        result = check_domain_constraint(df, **constraint_params)
        violation_indices = [v['index'] for v in result['violations']]
        return df.loc[list(set(violation_indices))]
    
    else:
        raise ValueError(f"Unknown constraint type: {constraint_type}")


def generate_constraint_report(df: pd.DataFrame, constraints: List[Dict]) -> str:
    """
    Generate human-readable constraint validation report.
    
    Args:
        df: Input DataFrame
        constraints: List of constraint definitions
    
    Returns:
        Formatted string report
    """
    results = validate_constraints(df, constraints)
    
    lines = [
        "=" * 60,
        "CONSTRAINT VALIDATION REPORT",
        "=" * 60,
        "",
        f"Total constraints: {results['summary']['total_constraints']}",
        f"Passed: {results['summary']['passed']}",
        f"Failed: {results['summary']['failed']}",
        "",
    ]
    
    for c in results['constraints']:
        status = "PASS" if c.get('holds', False) else "FAIL"
        lines.append(f"[{status}] {c['name']} ({c['type']})")
        
        if not c.get('holds', False):
            if 'violation_count' in c:
                lines.append(f"       Violations: {c['violation_count']}")
            if 'violations' in c and c['violations']:
                lines.append(f"       Sample: {c['violations'][0]}")
        lines.append("")
    
    return "\n".join(lines)


if __name__ == "__main__":
    # Demo
    students = pd.DataFrame({
        'id': [1, 2, 3, 4, 5],
        'name': ['Alice', 'Bob', 'Charlie', 'Alice', 'Eve'],  # Duplicate name for id 1 and 4
        'email': ['a@test.com', 'b@test.com', 'c@test.com', 'a@test.com', None],
        'age': [20, 22, -5, 25, 200],  # Invalid ages
        'status': ['active', 'inactive', 'active', 'unknown', 'active'],  # Invalid status
    })
    
    enrollments = pd.DataFrame({
        'student_id': [1, 2, 3, 99, 100],  # 99, 100 are orphans
        'course': ['CS101', 'CS101', 'CS102', 'CS101', 'CS102'],
    })
    
    print("Testing Constraints")
    print("=" * 60)
    
    # Uniqueness
    print("\n1. Uniqueness (id should be unique):")
    result = check_uniqueness(students, ['id'])
    print(f"   Holds: {result['holds']}, Duplicates: {result['duplicate_count']}")
    
    # Functional dependency
    print("\n2. FD (id -> name):")
    result = check_functional_dependency(students, ['id'], ['name'])
    print(f"   Holds: {result['holds']}, Violations: {result['violation_count']}")
    
    # Referential integrity
    print("\n3. Referential Integrity (enrollment.student_id -> students.id):")
    result = check_referential_integrity(enrollments, 'student_id', students, 'id')
    print(f"   Holds: {result['holds']}, Orphans: {result['orphan_count']}")
    print(f"   Orphan values: {result['orphan_values']}")
    
    # Domain constraint
    print("\n4. Domain (age between 0 and 150):")
    result = check_domain_constraint(students, 'age', min_value=0, max_value=150)
    print(f"   Holds: {result['holds']}, Violations: {result['violation_count']}")
    
    # Domain with allowed values
    print("\n5. Domain (status in {active, inactive, pending}):")
    result = check_domain_constraint(students, 'status', 
                                     allowed_values={'active', 'inactive', 'pending'})
    print(f"   Holds: {result['holds']}, Violations: {result['violation_count']}")
    
    # Batch validation
    print("\n\nBatch Validation Report:")
    constraints = [
        {'type': 'unique', 'name': 'PK_id', 'columns': ['id']},
        {'type': 'not_null', 'name': 'Required_fields', 'columns': ['name', 'email']},
        {'type': 'domain', 'name': 'Valid_age', 'column': 'age', 'min_value': 0, 'max_value': 150},
        {'type': 'domain', 'name': 'Valid_status', 'column': 'status', 
         'allowed_values': {'active', 'inactive', 'pending'}},
    ]
    print(generate_constraint_report(students, constraints))
