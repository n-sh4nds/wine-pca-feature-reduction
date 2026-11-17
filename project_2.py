# Program: Project 2 - Feature Reduction (Python)
# Purpose: Use PCA to help mitigate issues of multicollinearity and improve interpretability by removing redudant features. This will help increase the predictive power of the model. The dataset contains the results of chemical analysis on wines grown in the same region in Italy but derived from 3 different cultivars.

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from factor_analyzer import Rotator
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():

    wine_df = pd.read_csv("wine.csv") # read csv file into dataframe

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

    print("\n Dataset Summary")
    print(wine_df.info()) # print column titles, value counts, and datatypes of features


    # PEARSON'S CORRELATION COEFFICIENTS
    predictors = wine_df.drop(columns=["wine_class"]) # create new dataframe without the class identifier column
    corr_matrix = predictors.corr() # calculate correlation between features in dataframe
    # r=1 indicates perfect positive
    # r=0 indicates no correlation
    # r=-1 indicates perfect negative

    print("\nPearson's Correlation Coefficients:")
    print(corr_matrix.round(2)) # print each coefficient in matrix (rounded to 2 decimal places)

    wine_heatmap = sns.heatmap( # create heatmap showing correlation between features
        corr_matrix,
        linewidths = 0.5,
        cmap = "RdPu",
    )

    plt.title("Highly Correlated Features Heatmap")
    plt.tight_layout()
    plt.show() # print heatmap

    strong_corr_features = predictors[ # select the strongest correlated features for a scatter matrix
        ["alcohol", "total_phenols", "flavanoids", "od_ratio"]
    ]

    scatter_matrix = pd.plotting.scatter_matrix( # create scatter matrix to identify multicollinearity
        strong_corr_features,
        diagonal="hist",
        color="purple",
        hist_kwds={"color": "purple"}
    )

    plt.suptitle("Multicollinearity Scatter Matrix") # add centered super title over entire scatter matrix
    plt.tight_layout()
    plt.show() # print scatter matrix


    # PRINCIPAL COMPONENT ANALYSIS (PCA)
    scaler = StandardScaler() # standardize numeric features in predictors
    predictors_scaled = scaler.fit_transform(predictors)

    pca01 = PCA(n_components=13) # run principal PCA with all 13 features
    principal_comp = pca01.fit_transform(predictors_scaled)

    # calculate cumulative variance explained by the first (k) principal components
    variance = np.cumsum( # each component's variance contribution is added to that before it, C(k) = r₁ + r₂ + ... + rₖ
        pca01.explained_variance_ratio_
    )

    print("\nCumulative Explained Variance:")
    for component, variance in enumerate(variance, start=1):
        print(f"\nComponents 1-{component}: {variance:.2%}") # print cumulative proportions of total variance explained (2 decimals)

    pca02 = PCA(n_components=8) # run final PCA with only 8 components (8 components explain 92.01% of total variance)

    pca_scores = pca02.fit_transform(predictors_scaled) # fit PCA model to standardized data and transform it into 8 components

    loadings = ( # create loadings to measure feature relationships with components
        pca02.components_.T # transpose component table so rows represent features and columns represent components
        * np.sqrt(pca02.explained_variance_) # multiply PCA component weights by component's SD to convert values into loadings
    )


    # VARIMAX ROTATION
    rotator = Rotator(method="varimax") # create a varimax rotator to make variable loading's high on one factor only
    rotated_loadings = rotator.fit_transform(loadings)

    rotated_loadings_df = pd.DataFrame( # place rotated loadings inside a dataframe
        rotated_loadings,
        index=predictors.columns, # label rows with original features
        columns=["RC1", "RC2", "RC3", "RC4", "RC5", "RC6", "RC7", "RC8"] # label columns with rotated components
    )

    print("\n Varimax Rotation:")
    print(rotated_loadings_df.round(2)) # print loadings for each rotated component rounded to 2 decimals
    # |loading| >= 0.70 indicates a large loading which means the feature contributes greatly
    # loading < 0 indicates an inverse relationship between the feature and the rotated component

main()
