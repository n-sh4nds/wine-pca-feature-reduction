
"""
Program: Project 2 - Feature Reduction (Python)
Purpose: Use PCA to help mitigate issues of multicollinearity and improve interpretability by removing redundant features. This will help increase the predictive power of the model. The dataset contains the results of chemical analysis on wines grown in the same region in Italy but derived from 3 different cultivars.
"""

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

    print("\n Original Dataset Summary:")
    print(wine_df.info()) # print column titles, value counts, and datatypes of features


    # HIGHLY CORRELATED PAIRS
    predictors_df = wine_df.drop(columns=["wine_class"]) # create new dataframe without the class identifier column
    corr_matrix = predictors_df.corr() # calculate correlation between features in dataframe
    # r=1 indicates perfect positive
    # r=0 indicates no correlation
    # r=-1 indicates perfect negative

    print("\nPearson's Correlation Coefficients:")
    print(corr_matrix.round(2)) # print each coefficient in matrix

    print("\nMost Correlated Pairs of Features:")
    corr_features = corr_matrix.stack()[(corr_matrix.stack().abs() >= 0.70) & (corr_matrix.stack().abs() < 1.00)].round(2)
    print(corr_features) # print feature pairs from corr_matrix that have a coefficient with an absolute value between 0.70 and 1.00

    strong_corr_features = pd.unique(corr_features.index.to_frame(index=False).stack()) # group all the strongest correlated features by name

    corr_heatmap = sns.heatmap( # create heatmap to visually display the correlation between features
        corr_matrix,
        linewidths = 0.5,
        annot=True,
        fmt=".2f",
        cmap = "RdPu",
        annot_kws={"size":7},
        cbar_kws={"label": "Pearson's Correlation Coefficients"}
    )
    plt.title("Highly Correlated Features Heatmap")
    plt.tight_layout()
    plt.show() # print heatmap

    scatter_matrix = pd.plotting.scatter_matrix( # create scatter matrix of strongest correlated features
        predictors_df[strong_corr_features],
        diagonal="hist",
        color="purple",
        hist_kwds={"color": "purple"}
    )
    plt.suptitle("Multicollinearity Scatter Matrix") # add centered super title over entire scatter matrix
    plt.tight_layout()
    plt.show() # print scatter matrix to visually check the strongest redundant features


    # PRINCIPAL COMPONENT ANALYSIS (PCA)
    scaler = StandardScaler() # standardize the numeric features to improve interpretability
    predictors_scaled = scaler.fit_transform(predictors_df)

    pca01 = PCA(n_components=13) # run principal PCA with all 13 features
    principal_comp = pca01.fit_transform(predictors_scaled)

    print("\nComponents with Eigenvalues Greater Than 1:")
    for i, eig in enumerate(pca01.explained_variance_, start=1): # show components with eigenvalues >= 1.00
        if eig >= 1.00:
            print(f"Component {i}: Eigenvalue = {eig:.2f}")

    plt.plot( # create scree plot to help determine how many principal components to keep
        range(1, len(pca01.explained_variance_) + 1),
        pca01.explained_variance_,
        color="mediumvioletred",
        marker="o"
    )
    plt.axhline(y=1, color='magenta', linestyle='--') # create horizontal line at x=1
    plt.title("Plot of Eigenvalues")
    plt.xlabel("Component")
    plt.ylabel("Value")
    plt.show() # show plot of eigenvalues for a visual representation of how much variance each component holds

    # calculate cumulative variance explained by the first (k) principal components
    cumulative_variance = np.cumsum( # each component's variance contribution is added to that before it, C(k) = r₁ + r₂ + ... + rₖ
        pca01.explained_variance_ratio_
    )

    print("\nCumulative Explained Variance:")
    for component, variance in enumerate(cumulative_variance, start=1):
        print(f"Components 1-{component}: {variance:.2%}") # print cumulative proportions of total variance explained

    components_70 = np.argmax(cumulative_variance >= 0.70) + 1 # determine how many components are needed for 70% variance
    print(f"\nComponents needed for at least 70% variance: {components_70}")

    loadings = ( # calculate loadings to measure feature relationships with components
        pca01.components_.T # transpose component table so rows represent features and columns represent components
        * np.sqrt(pca01.explained_variance_) # multiply PCA component weights by component's SD to convert values into loadings
    )

    loadings_df = pd.DataFrame( # create dataframe of loadings (rows are features, columns are components)
            loadings,
            index=predictors_df.columns,
            columns=["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12", "C13"]
        )

    print("\nLoadings Table:")
    print(loadings_df.round(2)) # print loadings to show weights of features in each component


    # VARIMAX ROTATION
    top_components = loadings_df[['C1', 'C2', 'C3', 'C4']] # create dataframe of components chosen for varimax rotation

    rotator = Rotator(method="varimax") # create varimax rotator to find what features clearly belong to each component
    rotated_loadings = rotator.fit_transform(top_components)

    rotated_loadings_df = pd.DataFrame( # place rotated loadings inside a dataframe
        rotated_loadings.round(2),
        index=predictors_df.columns, # let rows represent features
        columns=["RC1", "RC2", "RC3", "RC4"] # let columns represent the rotated components
    )

    print("\n Varimax Rotation Loadings Table:")
    varimax_loadings = rotated_loadings_df.round(2)
    print(varimax_loadings) # print loadings for each rotated component rounded to 2 decimal places
    # |loading| >= 0.70 indicates a large loading which means the feature contributes greatly to the component
    # loading < 0 indicates an inverse relationship between the feature and the rotated component

    print("\nStrongest Feature-Component Associations After Varimax Rotation:")
    for row in varimax_loadings.index: # create for loop to check every feature of all 4 chosen components
        for column in varimax_loadings.columns:
            value = varimax_loadings.at[row, column]

            if value >= 0.70: # strong positive loading
                print(f"{row:<25} {column:<5} {value:>5.2f} {'Positive Correlation':>25}")
            if value <= -0.70: # strong negative loading
                print(f"{row:<25} {column:<5} {value:>5.2f} {'Negative Correlation':>25}")


    # FEATURE REDUCTION

    # create lists of the features with the strongest and weakest loadings in components chosen for PCA
    loading_by_feature = varimax_loadings.abs().max(axis=1)
    strong_features = loading_by_feature[loading_by_feature >= 0.7].index.tolist()
    weak_features = loading_by_feature[loading_by_feature < 0.7].index.tolist()

    # display strongest and weakest features including the feature pairs with strongest correlation
    print("\nPossible Features to Retain:", strong_features)
    print("\nPossible Features to Remove:", weak_features, strong_corr_features.tolist())

    # keep feature with the highest variance from group of strongest correlated features
    selected_strong_corr_feature = predictors_df[strong_corr_features].var().idxmax()

    # extract all highly correlated features then add selected highly correlated feature with highest variance to group of retained features with other strongest features
    retained_features = [f for f in strong_features if f not in strong_corr_features] + [selected_strong_corr_feature]

    print("\n\nFEATURES SELECTED FOR MODELING:")
    print(predictors_df[retained_features].columns.tolist())
    print()

main()
