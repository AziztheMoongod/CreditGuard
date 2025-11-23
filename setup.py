from setuptools import setup, find_packages
from setuptools import setup, find_packages

setup(
    name="credit_default_prediction",
    version="0.1",
    packages=find_packages(),
    install_requires=[
        "xgboost",
        "scikit-learn",
        "click",
        "joblib",
        "pandas"
    ],
    entry_points={
    "console_scripts": [
        "credit-predict=credit_default.cli:main",
    ],
},
)