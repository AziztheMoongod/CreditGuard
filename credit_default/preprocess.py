import numpy as np 
import pandas as pd 
from scipy.stats import skew 
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

# reducing skewness
def log_transform(series):
    return np.log1p(series)  

def sqrt_transform(series):
    return np.sqrt(series)

def winsorize(series, lower=0.01, upper=0.99):
    return series.clip(series.quantile(lower), series.quantile(upper))

# Main preprocessing
def load_and_preprocess(file_path):
    # Load dataset
    df = pd.read_csv(file_path)

    # Handle missing values
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(df["NumberOfDependents"].mode()[0])

    # Add Debt-to-Income Ratio
    df['DebtToIncomeRatio'] = df["DebtRatio"] / (df["MonthlyIncome"] + 1)

    # Columns with skewness to fix
    skew_columns = ['MonthlyIncome', 'DebtRatio', 'RevolvingUtilizationOfUnsecuredLines']

    # Transform MonthlyIncome
    df['MonthlyIncome'] = winsorize(df['MonthlyIncome'])
    df['MonthlyIncome'] = sqrt_transform(df['MonthlyIncome'])

    # Transform DebtRatio
    df['DebtRatio'] = log_transform(df['DebtRatio'])

    # Transform RevolvingUtilizationOfUnsecuredLines
    df['RevolvingUtilizationOfUnsecuredLines'] = winsorize(df['RevolvingUtilizationOfUnsecuredLines'], upper=0.99)
    df['RevolvingUtilizationOfUnsecuredLines'] = log_transform(df['RevolvingUtilizationOfUnsecuredLines'])

 # Print skewness after transform
    for col in skew_columns:
        print(f"{col} skewness after: {skew(df[col].dropna())}")

    return df


# Train-test split function
def get_train_test(file_path):
 df = load_and_preprocess(file_path)
 X = df.drop("SeriousDlqin2yrs", axis=1)
 y = df["SeriousDlqin2yrs"]
 return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

