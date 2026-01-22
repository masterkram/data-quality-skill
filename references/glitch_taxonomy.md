# Data Glitch Taxonomy

Data glitches are defects that compromise data quality. Understanding glitch types guides detection and repair strategies.

## Glitch Categories

### 1. Missing Data

**Value-level:** Individual cells are NULL/empty
- Easy to detect: `df.isnull().sum()`

**Record-level:** Entire rows missing from expected population
- Hard to detect: requires external reference

**Attribute-level:** Expected columns missing from schema
- Moderate: compare against schema documentation

**Missing Data Mechanisms:**

| Mechanism | Description | Implication |
|-----------|-------------|-------------|
| MCAR | Missing Completely At Random - no correlation | Safe to delete rows |
| MAR | Missing At Random - correlated with observed data | Imputation may work |
| MNAR | Missing Not At Random - correlated with missing value itself | Most problematic |

### 2. Inconsistent/Erroneous Data

**Syntactic errors:**
- Typos: "Jhon" instead of "John"
- Formatting: inconsistent date formats, phone formats
- Encoding: character encoding issues

**Semantic errors:**
- Wrong values: age = 250
- Contradictions: birth_date > current_date
- Constraint violations: duplicate primary keys

**Detection:**
- Constraint checking (FDs, referential integrity)
- Domain validation
- Pattern analysis

### 3. Anomalies and Outliers

**Point anomalies:** Single data points far from normal
- Age = -5 or Age = 200

**Contextual anomalies:** Abnormal in specific context
- Temperature = 90°F normal in summer, anomaly in winter

**Collective anomalies:** Groups of related points anomalous together
- Sudden spike in all sensor readings

**Detection methods:**
- Statistical: z-score, IQR, modified z-score
- ML-based: isolation forest, autoencoders, k-NN

### 4. Semantic Duplicates

Records referring to the same real-world entity with different representations:

```
Row 1: "John Smith", "123 Main St", "NYC"
Row 2: "J. Smith", "123 Main Street", "New York City"
```

**Detection:**
- Blocking to reduce comparison space
- Fuzzy matching with similarity metrics
- Clustering via transitive closure

### 5. Undocumented Data

Data without adequate metadata:
- Unknown column meanings
- Missing data dictionaries
- Unclear units of measurement
- No lineage/provenance information

**Symptoms:**
- Column names like "col1", "field_a", "x"
- No documentation about allowed values
- Ambiguous semantics

## Glitch Complexes

Real data often has compound glitch patterns:

### Multi-type Glitch
Single value has multiple glitch types:
- Value is both an outlier AND inconsistent with constraint

### Concomitant Glitches
Same record has glitches in multiple columns:
- Missing name AND invalid email AND outlier age

### Multi-occurrent Glitches
Same glitch type appears across many records:
- 1000 records all missing the same field

## Detection Complexity Factors

### Relevance
Severity varies by domain:
- Missing email: critical for marketing, irrelevant for shipping

### Ambiguity
Boundary between valid/invalid unclear:
- Is age 120 an error or just rare?

### Complex Dependencies
One glitch can mask another:
- Missing value hides what would be a constraint violation

### Dynamic Nature
Glitch types evolve:
- New data sources introduce new error patterns

## Glitch Quantification

### Per-value scoring
```python
glitch_signature = [has_missing, has_outlier, has_format_error, ...]
glitch_score = sum(weight[i] * signature[i] for i in range(len(signature)))
```

### Global scoring
```python
total_glitch_score = sum(all_value_scores) / total_values
```

## Detection Priority

1. **Start broad:** Profile entire dataset (profiling script)
2. **Identify patterns:** Find common glitch types
3. **Prioritize:** Focus on high-impact, high-frequency issues
4. **Deep dive:** Investigate root causes of priority glitches
