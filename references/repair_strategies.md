# Data Repair Strategies

Repairing data quality issues involves trade-offs between data loss, accuracy, and computational cost.

## Fundamental Concept: Minimal Repair

**Minimal repair** = smallest change that removes constraint violations.

Key insight: When a constraint is violated, it's ambiguous which value is wrong. Minimal repair preserves as much original data as possible.

## Missing Data Strategies

### Deletion Methods

**Listwise deletion:** Remove entire row if any value missing
```python
df_clean = df.dropna()
```
- Pros: Simple, preserves relationships in remaining data
- Cons: Can lose significant data, only valid under MCAR
- Use when: < 5% missing, confirmed MCAR

**Pairwise deletion:** Use available data for each calculation
```python
df.dropna(subset=['col1', 'col2'])  # Only for this analysis
```
- Pros: Preserves more data
- Cons: Different N for different analyses
- Use when: Analysis-specific completeness needed

**Attribute deletion:** Remove columns with too much missing
```python
df.drop(columns=[col for col in df if df[col].isnull().mean() > 0.5])
```
- Use when: Column > 50% missing, not critical

### Imputation Methods

**Simple imputation:**

| Method | Formula | Best for |
|--------|---------|----------|
| Mean | `df[col].fillna(df[col].mean())` | Numeric, normal distribution |
| Median | `df[col].fillna(df[col].median())` | Numeric, skewed/outliers |
| Mode | `df[col].fillna(df[col].mode()[0])` | Categorical |
| Constant | `df[col].fillna(value)` | Domain-specific defaults |
| Forward fill | `df[col].ffill()` | Time series |

**Warnings:**
- Mean/median underestimates variance
- Weakens correlations between variables
- Can introduce bias if not MCAR

**Model-based imputation:**

```python
# Regression imputation
from scripts.missing_data import impute_regression
df_imputed = impute_regression(df, target='income', predictors=['age', 'education'])
```
- Preserves relationships better
- Still underestimates variance unless noise added

**Multiple imputation:**
1. Impute multiple times with random variation
2. Analyze each imputed dataset
3. Pool results accounting for imputation uncertainty

### Indicator Method

Add binary flag for missingness (useful for ML):
```python
df['col_missing'] = df['col'].isnull().astype(int)
df['col'] = df['col'].fillna(df['col'].median())
```

## Duplicate Repair Strategies

### Record Selection

**Survivor strategy:** Keep most complete record
```python
from scripts.duplicate_detection import merge_records
survivor = merge_records(df, cluster, strategy='most_complete')
```

**First/Last:** Keep chronologically first or latest
- Use when: temporal precedence matters

### Record Fusion

**Attribute-based:** Create composite record
```python
merged = merge_records(df, cluster, strategy='combine')
# Takes first non-null value for each attribute
```

**Aggregation rules by data type:**
- Numeric: max, min, avg, sum (depends on semantics)
- String: longest, most recent, most frequent
- Date: earliest, latest

### Post-merge Actions

Update foreign keys in related tables:
```python
# After merging records 2,3,4 into record 1
other_table['fk_col'] = other_table['fk_col'].replace({2: 1, 3: 1, 4: 1})
```

## Constraint Violation Repair

### Deletion vs. Modification

**Tuple deletion:** Remove violating rows entirely
- Simple but loses information
- May cascade to dependent tables

**Value modification:** Update values to satisfy constraints
- Preserves more data
- Risk of introducing other errors

### Consistent Query Answering (CQA)

Instead of repairing data, return query results consistent across ALL possible minimal repairs.

```sql
-- Original: SELECT * FROM Students
-- CQA version: Only return students with no FD conflicts
SELECT * FROM Students s1
WHERE NOT EXISTS (
    SELECT * FROM Students s2
    WHERE s1.id = s2.id AND s1.name != s2.name
)
```

### Active Integrity Constraints

Specify repair actions with constraints:
```
IF violation(student_id -> name) THEN keep_most_recent
IF violation(age BETWEEN 0 AND 150) THEN set_null
```

## Anomaly/Outlier Repair

### Correction strategies

**Capping/Winsorization:** Replace extremes with boundary values
```python
lower, upper = df['col'].quantile([0.01, 0.99])
df['col'] = df['col'].clip(lower, upper)
```

**Deletion:** Remove outlier rows
- Risk of bias if outliers are systematic

**Imputation:** Treat as missing and impute
```python
df.loc[outlier_mask, 'col'] = np.nan
df = impute_median(df, 'col')
```

**Investigation:** Verify if genuine extreme or error
- Sometimes outliers are real and important!

## Repair Decision Framework

```
1. Assess impact
   - How critical is this data?
   - What's the cost of wrong repair vs. no repair?

2. Understand cause
   - Systematic error → fix at source
   - Random error → statistical repair

3. Choose strategy
   - Low risk: aggressive cleaning
   - High risk: conservative (CQA, flagging)

4. Validate
   - Check repair didn't introduce new issues
   - Compare distributions before/after
   - Verify business logic still holds

5. Document
   - Record what was changed and why
   - Enable audit trail
```

## Best Practices

1. **Never destroy original data** - keep backups
2. **Document all transformations** - reproducibility
3. **Prefer prevention** - fix data entry, not downstream
4. **Validate repairs** - check for unintended consequences
5. **Consider context** - repair strategy depends on use case
