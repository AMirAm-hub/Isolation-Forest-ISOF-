# Isolation Forest - Wine Quality Anomaly Detection

## Overview

This project uses **Isolation Forest**, an unsupervised machine learning algorithm, to detect anomalies (outliers) in the Wine Quality dataset.

The model analyzes wine characteristics and identifies unusual samples without using labeled data.

## Dataset

The dataset used in this project is the **Wine Quality Red Dataset**.

Features used for anomaly detection:

* Fixed acidity
* Volatile acidity
* Citric acid
* Residual sugar
* Chlorides
* Free sulfur dioxide
* Total sulfur dioxide
* Density
* pH
* Sulphates
* Alcohol

The `quality` column was removed because it is a target label and should not be used during unsupervised anomaly detection.

## Algorithm

### Isolation Forest

Isolation Forest detects anomalies by isolating data points using random decision trees.

Anomalies usually require fewer splits to isolate compared to normal data points.

## Model Parameters

```python
n_estimators = 100
max_samples = 512
contamination = "auto"
random_state = 42
```

### Parameter Description

* `n_estimators`: Number of trees in the forest.
* `max_samples`: Number of samples used to build each tree.
* `contamination`: Controls the expected proportion of outliers.
* `random_state`: Ensures reproducible results.

## Visualization

The model is trained using all numerical features.

For visualization, two features are selected:

* Alcohol
* Density

The visualization shows:

* Blue points → Normal samples
* Red X points → Detected outliers

## Libraries

* Python
* Pandas
* Scikit-learn
* Seaborn
* Matplotlib

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python Isolation_Forest.PY
```

## Project Goal

The goal of this project is to practice anomaly detection techniques and understand how Isolation Forest can be applied to real-world datasets.
