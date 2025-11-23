import pickle
from scipy.stats import skew 
from sklearn.model_selection import train_test_split,RandomizedSearchCV
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from credit_default.preprocess import get_train_test

file_path = r"C:\Users\Aziz\Desktop\credit_default_predictions\cs-training.csv"

x_train, x_test, y_train , y_test = get_train_test(file_path)

# scaling skewed financial data 
log_reg_pipeline = Pipeline([
    ("scaler", RobustScaler()),               
    ("model", LogisticRegression(max_iter=1000)) 
])
log_reg_pipeline.fit(x_train, y_train)
y_pred = log_reg_pipeline.predict(x_test)
y_proba_dt = log_reg_pipeline.predict_proba(x_test)[:,1]

# evaluation 
print("roc_auc score", roc_auc_score(y_test,y_proba_dt))
print("classification report ", classification_report(y_test,y_pred))

# decision trees
Dc_reg_pipeline = Pipeline([
    ("scaler", RobustScaler()),               
    ("model", DecisionTreeClassifier(max_depth = 5, random_state = 42)) 
])

Dc_reg_pipeline.fit(x_train,y_train)
y_pred_dc = Dc_reg_pipeline.predict(x_test)
y_proba_dc = Dc_reg_pipeline.predict_proba(x_test)[:,1]

# evaluation 
print("roc_auc score_dc", roc_auc_score(y_test,y_proba_dc))
print("classification report_dc", classification_report(y_test,y_pred_dc))

#using random forest pipeline 
rf_reg_pipeline = Pipeline([("model", RandomForestClassifier(n_estimators=200, max_depth=5, random_state = 42, n_jobs = -1)) 
])

rf_reg_pipeline.fit(x_train,y_train)
y_pred_rf =rf_reg_pipeline.predict(x_test) 
y_pred_proba_rf = rf_reg_pipeline.predict_proba(x_test)[:,1]

# evaluation 
print("roc_auc score_rf", roc_auc_score(y_test,y_pred_proba_rf))
print("classification report_rf", classification_report(y_test,y_pred_rf))
