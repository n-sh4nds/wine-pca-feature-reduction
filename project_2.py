"""
Program: Project 2 - Feature Reduction (Python)
Purpose: Use PCA to help mitigate issues of multicollinearity and improve interpretability by removing redudant features. This will help increase the predictive power of the model. The dataset contains the results of chemical analysis on wines grown in the same region in Italy but derived from 3 different cultivars.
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
    print(corr_matrix.stack()[(corr_matrix.stack() >= abs(0.70)) & (corr_matrix.stack() < 1.00)].round(2)) # print feature pairs from corr_matrix that have an absolute value of 0.70 or greater and are less than 1.00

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

    strong_corr_features = predictors_df[ # select the strongest correlated features for a scatter matrix
            ["flavanoids", "total_phenols", "od_ratio"]
    ]

    scatter_matrix = pd.plotting.scatter_matrix( # create scatter matrix of strongest correlated features
        strong_corr_features,
        diagonal="hist",
        color="purple",
        hist_kwds={"color": "purple"}
    )
    plt.suptitle("Multicollinearity Scatter Matrix") # add centered super title over entire scatter matrix
    plt.tight_layout()
    plt.show() # print scatter matrix to visually check the strongest redundant features


    # PRINCIPAL COMPONENT ANALYSIS (PCA)
    scaler = StandardScaler() # standardize the numeric features
    predictors_scaled = scaler.fit_transform(predictors_df)

    pca01 = PCA(n_components=13) # run principal PCA with all 13 features
    principal_comp = pca01.fit_transform(predictors_scaled)

    print("\nComponents with Eigenvalues Greater Than 1:")
    for i, eig in enumerate(pca01.explained_variance_, start=1): # show components with eigenvalues >= 1.00
        if eig >= 1.00:
            print(f"Component {i}: Eigenvalue = {eig:.2f}")

    plt.plot( # create scree plot to determine how many principal components to keep
        range(1, len(pca01.explained_variance_) + 1),
        pca01.explained_variance_,
        color="mediumvioletred",
        marker="o"
    )
    plt.axhline(y=1, color='magenta', linestyle='--') # create horizontal line at x=1
    plt.title("Plot of Eigenvalues")
    plt.xlabel("Component")
    plt.ylabel("Value")
    plt.show() # show eigenvalue plot for a visual representation of how much variance each component holds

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

    varimax_loadings = rotated_loadings_df.round(2)
    print("\n Varimax Rotation Loadings Table:")
    print(varimax_loadings) # print loadings for each rotated component rounded to 2 decimals
    # |loading| >= 0.70 indicates a large loading which means the feature contributes greatly to the component
    # loading < 0 indicates an inverse relationship between the feature and the rotated component

    print("\nStrongest Feature-Component Associations After Varimax Rotation:")
    for row in varimax_loadings.index: # create for loop to get every feature of all 4 chosen components
        for column in varimax_loadings.columns:
            value = varimax_loadings.at[row, column]

            if value >= 0.70: # strong positive loading
                print(f"{row:<25} {column:<5} {value:>5.2f} {'Positive Correlation':>25}")
            if value <= -0.70: # strong negative loading
                print(f"{row:<25} {column:<5} {value:>5.2f} {'Negative Correlation':>25}")


    # FEATURE REDUCTION
    print("\n\nPCA was used after standardizing all 13 predictors. PCA was used to examine how the original variables contribute to the major components. Combined with the correlation results, this showed that flavanoids and od_ratio contained overlapping information with total_phenols. Therefore, total_phenols was retained as the representative feature, while flavanoids and od_ratio were removed. The scree plot and cumulative variance showed that four components explain at least 70% of the total variance. The strongest relevant correlations in the dataset are total_phenols, flavanoids, and od_ratio. This shows that these features provide overlapping information, so to reduce overfitting, I will keep total_phenols and remove the other 2 features in order to minimize redundancy and preserve interpretability. The final set of features removes flavanoids and od_ratio.")

    removed_features = ["flavanoids", "od_ratio"]

    reduced_predictors = predictors_df.drop(columns=removed_features)

    print("\nFeatures Kept After Feature Reduction:")
    print(reduced_predictors.columns.tolist())
    print("\n")

main()
