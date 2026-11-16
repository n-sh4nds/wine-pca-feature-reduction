
# Program: Project 2 - Feature Reduction
# Language Used: Python
# Packages Used: pandas, numpy, seaborn, matplotlib, scikit-learn, factor-analyzer
# Purpose: Use PCA to help mitigate issues of multicollinearity and improve interpretability by removing redudant features in the dataset (wine.csv). This will help increase the predictive power of the model.

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from factor_analyzer import Rotator
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():

    # DATA LOADING
    wine_df = pd.read_csv("wine.csv") # read CSV file into DataFrame

    wine_df.rename(columns={ # rename columns for readability
        'Wine_Class': 'wine_class',
        'Alcohol': 'alcohol',
        'Malic acid': 'malic_acid',
        'Ash': 'ash_content',
        'Alcalinity of ash  ': 'ash_alkalinity',
        'Magnesium': 'magnesium_level',
        'Total phenols': 'total_phenols',
        'Flavanoids': 'flavanoids',
        'Nonflavanoid phenols': 'nonflavanoid_phenols',
        'Proanthocyanins': 'proanthocyanins',
        'Color intensity': 'color_intensity',
        'Hue': 'color_hue',
        'OD280_OD315 of diluted wines': 'od_ratio',
        'Proline': 'proline_level',
    }, inplace=True)

    print(wine_df.info()) # show all column titles and datatypes in the dataset


    # PEARSON'S CORRELATION COEFFICIENT (r=1: perfect positive, r=0: no correlation, r=-1: perfect negative)
    wine_df = wine_df.select_dtypes(include=[np.number])
    corr_matrix = wine_df.corr()

    print("\nPearson's Correlation Coefficients:")
    print(corr_matrix.round(2)) # round each coefficient in the matrix to 2 decimal places

    wine_heatmap = sns.heatmap( # print heatmap showing correlation between features
        corr_matrix,
        linewidths = 0.5,
        cmap = "RdPu",
    )
    plt.title("Highly Correlated Features Heatmap")
    plt.tight_layout()
    plt.show()


    # PRINCIPAL COMPONENT ANALYSIS (PCA)
    X = wine_df.drop(columns=["wine_class"]) # drop the class identifier column

    scaler = StandardScaler() # standardize the numeric features in the dataset
    X_scaled = scaler.fit_transform(X)

    pca01 = PCA(n_components=13) # Run PCA with all 13 features

    principal_comp = pca01.fit_transform(X_scaled)

    print("Cumulative Explained Variance:")
    # Print the cumulative proportions of total variance explained
    print(np.cumsum(pca01.explained_variance_ratio_)) # Let (k) represent the number of components, C(k) = r₁ + r₂ + ... + rₖ




main()
