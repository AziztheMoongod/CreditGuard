import joblib 
import matplotlib.pyplot as plt
from xgboost import plot_importance

# load the model
xgb_model = joblib.load("xgb_credit_model.pkl")
# plot feature importance 
plt.figure(figsize=(12,8))
plot_importance(xgb_model,importance_type = "gain", max_num_features = 15)
plt.title("xgboost feature importance")
plt.show()