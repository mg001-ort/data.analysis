import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import os

# Set up nice plot style
sns.set(style="whitegrid")

def load_iris():
    try:
        iris = load_iris()
        df = pd.DataFrame(iris.data, columns=iris.feature_names)
        df['species'] = iris.target_names[iris.target]
        return df
    except:
        print("Oops, couldn't load the Iris dataset!")
        return None

def check_data(df):
    print("First 5 rows:")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing values:")
    print(df.isnull().sum())
    if df.isnull().any().any():
        df.fillna(df.mean(numeric_only=True), inplace=True)
        print("Filled missing values with averages.")
    return df

def analyze_data(df):
    print("\nBasic stats:")
    print(df.describe())
    print("\nAverage values by species:")
    print(df.groupby('species').mean())

def make_plots(df):
    # Create directory for plots
    os.makedirs("Fetched_Images", exist_ok=True)
    
    # 1. Line plot: Average features by