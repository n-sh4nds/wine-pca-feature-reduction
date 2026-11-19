# Wine PCA Feature Reduction

This project uses the UCI Wine Recognition dataset to explore multicollinearity
and reduce redundant features with principal component analysis (PCA).

## What it does

- Loads and renames the 13 wine chemistry features in `wine.csv`
- Reports feature correlations and visualizes highly correlated variables
- Standardizes the predictors and runs PCA
- Examines eigenvalues, explained variance, and component loadings
- Applies Varimax rotation to the first four components
- Identifies a reduced set of features for modeling

## Requirements

Python 3 with:

```bash
pip install numpy pandas seaborn matplotlib scikit-learn factor-analyzer
```

## Run

From the repository root:

```bash
python project_2.py
```

The script prints the analysis results and opens its plots. The same analysis is
also available in `project_2.ipynb`.

## Data

`wine.csv` contains 178 wine samples from three cultivars and 13 continuous
chemical measurements. `wine.names` provides the original dataset description.

