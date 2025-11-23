import os
import joblib
from sklearn.model_selection import train_test_split,RandomizedSearchCV
from sklearn.metrics import roc_auc_score, classification_report
from credit_default.preprocess import get_train_test
from xgboost import XGBClassifier

file_path = r"C:\Users\Aziz\Desktop\credit_default_predictions\cs-training.csv"

# baseline model
def train_model():
 x_train, x_test, y_train , y_test = get_train_test(file_path)
 scale = (y_train.value_counts()[0]/y_train.value_counts()[1])
 xgb_model = XGBClassifier(eval_metric="auc",scale_pos_weight= scale, random_state = 42)
 xgb_model.fit(x_train,y_train)


 # evaluate the model
 xgb_pred = xgb_model.predict(x_test)
 y_pred_proba_xgb = xgb_model.predict_proba(x_test)[:,1]
 print("roc_auc score_xgb", roc_auc_score(y_test,y_pred_proba_xgb))

 param_dist = {
    "n_estimators": [100, 200, 500],
    "max_depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.01, 0.05, 0.1, 0.3],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "gamma": [0, 0.1, 0.5, 1],
    "min_child_weight": [1, 3, 5, 7]
 }

# Randomized Search
 random_search = RandomizedSearchCV(
    estimator= xgb_model,
    param_distributions=param_dist,
    n_iter=20,                 # number of combinations to try
    scoring="roc_auc",
    cv=3,                      # 3-fold cross-validation
    verbose=2,
    random_state=42,
    n_jobs=-1
)

 random_search.fit(x_train,y_train)
# print("best parameters", random_search.best_params_)
# print("best auc", random_search.best_score_)

 xgb_best = random_search.best_estimator_
 xgb_best_proba = xgb_best.predict_proba(x_test)[:,1]
 auc = roc_auc_score(y_test,xgb_best_proba)
 print(f"✅ Best model AUC: {auc:.4f}")
 print("Best parameters:", random_search.best_params_)

 os.makedirs("models", exist_ok= True)

 #save the model 
 model_path = os.path.join("models","xgb_credit_model.pkl")
 joblib.dump(xgb_best,model_path)

 return xgb_best,auc

if __name__ == "__main__":
  train_model()