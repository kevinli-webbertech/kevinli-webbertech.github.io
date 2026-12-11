# Model Monitoring and Data Drift

A deployed model's accuracy can erode over time even when its code never changes, because real-world data keeps shifting. A simulated example: performance falls below the threshold in June, followed by a validated model replacement in August.

## Types of model drift

| Drift type | Description | Financial market example |
|---|---|---|
| Data drift | Input distribution changes | Market volatility increases |
| Concept drift | Input-output relationship changes | RSI signals become less predictive |
| Label drift | Target distribution changes | Bullish days become less frequent |
| Performance degradation | Prediction quality declines | Trading signal accuracy falls |

## Basic drift detection

```bash
pip install scipy numpy
```

```python
import numpy as np
from scipy.stats import ks_2samp
rng = np.random.default_rng(42)
training_data = rng.normal(loc=50, scale=10, size=1000)
production_data = rng.normal(loc=65, scale=10, size=1000)
statistic, p_value = ks_2samp(training_data, production_data)
print("KS statistic:", statistic)
print("P-value:", p_value)
if p_value < 0.05:
    print("Potential data drift detected")
else:
    print("No significant drift detected")
```

The Kolmogorov-Smirnov test compares two distributions. Production drift detection should also consider effect size, sample size, multiple testing, and business impact. Data drift alone does not necessarily mean that a model needs retraining.

## Model monitoring with Evidently AI

```python
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, ClassificationPreset

# Reference data (training distribution)
reference_data = pd.read_csv("reference_data.csv")

# Current production data
current_data = pd.read_csv("current_data.csv")

# Create drift report
report = Report(metrics=[
    DataDriftPreset(),
    ClassificationPreset(),
])

report.run(reference_data=reference_data, current_data=current_data)
report.save_html("drift_report.html")
print("Report saved to drift_report.html")
```
