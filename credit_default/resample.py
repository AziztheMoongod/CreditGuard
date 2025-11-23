import pandas as pd
from credit_default.preprocess import get_train_test
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier ,plot_importance
from sklearn.metrics import roc_auc_score

file_path = r"C:\Users\Aziz\Desktop\credit_default_predictions\cs-training.csv"
x_train, x_test, y_train , y_test = get_train_test(file_path)

print("value count before sampling", y_train.value_counts())

smote = SMOTE(random_state=42)
x_res,y_res = smote.fit_resample(x_train,y_train)

print("values count after sampling",y_res.value_counts())

#xgb using resampling techniques 

# baseline model
xgb_model = XGBClassifier(eval_metric="auc",random_state = 42)
xgb_model.fit(x_res,y_res)


# evaluate the model
xgb_pred = xgb_model.predict(x_test)
y_pred_proba_xgb = xgb_model.predict_proba(x_test)[:,1]
print("roc_auc score_xgb", roc_auc_score(y_test,y_pred_proba_xgb))