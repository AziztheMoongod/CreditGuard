import shap
import joblib
import pandas as pd 
from credit_default.preprocess import get_train_test

file_path = r"C:\Users\Aziz\Desktop\credit_default_predictions\cs-training.csv"
x_train, x_test, y_train , y_test = get_train_test(file_path)

xgb_model = joblib.load("xgb_credit_model.pkl")

x_sample = x_test.sample(500,random_state = 42)

explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer(x_sample)
shap.summary_plot(shap_values,x_sample)