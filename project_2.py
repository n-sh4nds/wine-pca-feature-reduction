
# Program: Project 2 - Feature Reduction (Python)
# Purpose: Use PCA to help mitigate issues of multicollinearity and improve interpretability by removing redudant features. This will help increase the predictive power of the model. The dataset contains the results of chemical analysis on wines grown in the same region in Italy but derived from three different cultivars.

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from factor_analyzer import Rotator
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():

    wine_df = pd.read_csv("wine.csv") # read csv file into dataframe

    wine_df.rename(columns={ # rename columns in wine_df for readability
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
    print(wine_df.info()) # print column titles, value counts, and datatypes of all features


    # PEARSON'S CORRELATION COEFFICIENTS
    predictors = wine_df.drop(columns=["wine_class"]) # create new dataframe without class identifier column
    corr_matrix = predictors.corr() # calculate correlation between features in dataframe
    # r=1 indicates perfect positive
    # r=0 indicates no correlation
    # r=-1 indicates perfect negative

    print("\nPearson's Correlation Coefficients:")
    print(corr_matrix.round(2)) # print each coefficient in the matrix rounded to 2 decimal places

    wine_heatmap = sns.heatmap( # create heatmap showing correlation between features
        corr_matrix,
        linewidths = 0.5,
        cmap = "RdPu",
    )

    plt.title("Highly Correlated Features Heatmap")
    plt.tight_layout()
    plt.show() # print the heatmap

    strong_corr_features = predictors[ # select strongly correlated features
        ["alcohol", "total_phenols", "flavanoids", "od_ratio"]
    ]

    scatter_matrix = pd.plotting.scatter_matrix( # create scatter matrix with 4 strongest correlated features to identify multicollinearity
        strong_corr_features,
        diagonal="hist",
        color="purple",
        hist_kwds={"color": "purple"}
    )

    plt.suptitle("Multicollinearity Scatter Matrix") # add centered super title over the entire scatter matrix
    plt.tight_layout()
    plt.show() # print the scatter matrix


    # PRINCIPAL COMPONENT ANALYSIS (PCA)
    scaler = StandardScaler() # standardize the numeric features in the dataset
    predictors_scaled = scaler.fit_transform(predictors)

    pca01 = PCA(n_components=13) # run PCA with all 13 features
    principal_comp = pca01.fit_transform(predictors_scaled)

    variance = np.cumsum( # let (k) represent the number of components, C(k) = r₁ + r₂ + ... + rₖ
        pca01.explained_variance_ratio_
    )

    print("\nCumulative Explained Variance:") # print cumulative proportions of total variance explained
    for component, variance in enumerate(variance, start=1):
        print(f"\nComponents 1 to {component}: {variance:.2%}")

    pca02_rot = PCA(n_components=8) # run PCA with only 8 components to achieve 92.01% of total variance

    pca_scores = pca02_rot.fit_transform(predictors_scaled) # learn PCA components and transform standardized data into 8 components

    loadings = ( # convert PCA component weights into loadings
        pca02_rot.components_.T # transpose pca02_rot so rows are now features and columns are now components
        * np.sqrt(pca02_rot.explained_variance_) # convert component variance to SD to scale PCA weights into loadings
    )


    # VARIMAX ROTATION
    rotator = Rotator(method="varimax") # create a varimax rotator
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
