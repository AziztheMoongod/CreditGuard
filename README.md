# Credit Default Prediction 🚀

This project builds a machine learning model to predict the probability of credit default using the **XGBoost Classifier**.  
It covers the full ML pipeline: preprocessing, feature engineering, model training,model comparison, hyperparameter tuning, feature importance, SHAP interpretation, and deployment.  

---

## 📂 Project Structure

credit_default_prediction/
│── credit_default/
│ ├── init.py
│ ├── preprocess.py # Data preprocessing & feature engineering
│ ├── model.py # Model training, evaluation & saving
| ├── model_selection #comparative study of baseline logistics regression, DecisionTree Classifier and Randomforest Classifier using the roc-auc score
| ├── resample.py #comparing the effect of SMOTE resampling technique against XGBClassifier's scale_pos_weight
│ ├── shap_analysis.py # SHAP explainability
│ ├── utils.py # Helper functions
│── models/
│ ├── model.pkl # Trained model file
│── requirements.txt
│── setup.py
│── README.md