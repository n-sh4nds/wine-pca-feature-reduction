# Name: Nadia Shands-Speight
# Date: 11/15/2026
# Program Name: Project 2 - Feature Reduction
# Purpose: This program
# Primary source: Forina, M. et al., PARVUS — An Extendible Package for Data Exploration, Classification and Correlation, Institute of Pharmaceutical and Food Analysis and Technologies, Genoa, Italy.
# Date of original collection: July 1991

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

def main():

    wine_df = pd.read_csv("wine.csv") # read CSV file into DataFrame

    wine_df.rename(columns={
        'Wine_Class': 'wine_class',
        'Alcohol': 'alcohol_pct',
        'Malic acid': 'malic_acid',
        'Ash': 'ash_content',
        'Alkalinity of ash': 'ash_alkalinity',
        'Magnesium': 'magnesium_level',
        'Total phenols': 'total_phenols',
        'Flavanoids': 'flavanoids',
        'Nonflavanoid phenols': 'nonflav_phenols',
        'Proanthocyanins': 'proanthocyanins',
        'Color intensity': 'color_intensity',
        'Hue': 'color_hue',
        'OD280_OD315 of diluted wines': 'od_ratio',
        'Proline': 'proline_level',
    }, inplace=True)

    print(wine_df.info())

main()
