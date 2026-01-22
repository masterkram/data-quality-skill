# Data Quality Dimensions

Data quality is determined by "fitness for use" - the capability of data to meet requirements for a given context.

## Core Dimensions

### Accuracy
Data correctly represents the real-world entity or event.

**Measurement:**
- Compare against authoritative source (gold standard)
- Expert review sampling
- Cross-reference validation

**Common Issues:**
- Typos and transcription errors
- Outdated information
- Measurement errors

### Completeness
All required data values are present.

**Levels:**
- Schema completeness: all expected attributes exist
- Column completeness: % non-null values per column
- Population completeness: all expected records present

**Measurement:**
```python
completeness = (non_null_count / total_count) * 100
```

### Consistency
Data values don't contradict each other across the dataset or systems.

**Types:**
- Intra-record: values within same record consistent (age matches birth date)
- Inter-record: values across records consistent (no duplicate IDs)
- Cross-system: same entity has consistent values in different databases

**Measurement:**
- Constraint violation counts
- Cross-reference mismatches

### Timeliness
Data is current enough for the intended use.

**Aspects:**
- Currency: when data was last updated
- Volatility: how often data changes
- Latency: delay between real-world change and data update

**Measurement:**
```python
timeliness_score = 1 - (current_time - last_update) / max_acceptable_age
```

### Validity
Data conforms to defined formats, types, and ranges.

**Checks:**
- Data type validation
- Format validation (dates, emails, phones)
- Range/domain validation
- Pattern matching

### Uniqueness
No unintended duplicates exist.

**Levels:**
- Primary key uniqueness
- Natural key uniqueness
- Entity-level deduplication

## Extended Dimensions

### Relevance
Data is applicable and useful for the task.

### Interpretability  
Data meaning is clear and unambiguous (well-documented).

### Accessibility
Authorized users can easily obtain the data.

### Credibility
Data comes from trustworthy sources.

## Business Context

Different uses require different quality priorities:

| Use Case | Priority Dimensions |
|----------|-------------------|
| Financial reporting | Accuracy, Completeness, Consistency |
| Real-time analytics | Timeliness, Availability |
| Customer communications | Accuracy, Completeness |
| ML model training | Completeness, Consistency, Validity |
| Regulatory compliance | Accuracy, Completeness, Auditability |

## Measuring Overall Quality

**Weighted composite score:**
```python
quality_score = sum(weight[dim] * score[dim] for dim in dimensions) / sum(weights)
```

**Quality thresholds:**
- Critical: < 70% - Immediate attention required
- Warning: 70-90% - Improvement needed
- Acceptable: > 90% - Monitor for degradation
