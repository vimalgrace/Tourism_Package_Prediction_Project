
# import necessary libraries
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import classification_report
import joblib
import mlflow

# Set the tracking URL for MLflow
mlflow.set_tracking_uri("http://localhost:5000")

# Set the name for the experiment
mlflow.set_experiment("Tourist_package_prediction_experiment")

# Load the train and test sets which is saved as artifacts
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest = pd.read_csv("ytest.csv").squeeze()

# list the categorical, numerical and target variables
categorical_variables = ["TypeofContact", "CityTier", "Occupation", "Gender", "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar", "MaritalStatus", "Passport", "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "Designation"]
numeric_variables = ["Age", "DurationOfPitch", "NumberOfTrips", "MonthlyIncome"]
target_col = "ProdTaken"

# convert categorical variables to object type
for col in categorical_variables:
  Xtrain[col] = Xtrain[col].astype(object)
  Xtest[col] = Xtest[col].astype(object)

# convert numerical variables to float type
for col in numeric_variables:
  Xtrain[col] = Xtrain[col].astype(float)
  Xtest[col] = Xtest[col].astype(float)

# Set the class weight to handle class imbalance
class_weight = ytrain.value_counts()[0]/ytrain.value_counts()[1]
print(f"class weight = {class_weight}")

# Define the preprocessing steps
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_variables),
    (OneHotEncoder(handle_unknown = "ignore"), categorical_variables)
)

# Define base XGBoost model
xgb_model = xgb.XGBClassifier(scale_pos_weight = class_weight, random_state = 42)

# Define the hyperparameter grid
param_grid = {
    "xgbclassifier__n_estimators": [50, 75, 100, 150],
    "xgbclassifier__max_depth": [2, 3, 4, 5],
    "xgbclassifier__colsample_bytree": [0.4, 0.5, 0.6],
    "xgbclassifier__colsample_bylevel": [0.4, 0.5, 0.6],
    "xgbclassifier__learning_rate": [0.01, 0.05, 0.1],
    "xgbclassifier__reg_lambda": [0.4, 0.5, 0.6]
}

# Model pipeline
model_pipeline = make_pipeline(preprocessor, xgb_model)

# Start MLflow run
with mlflow.start_run():

  # Hyperparameter tuning
  random_search = RandomizedSearchCV(model_pipeline, param_grid, cv = 5, n_jobs= -1, scoring = "recall", n_iter = 50)
  random_search.fit(Xtrain, ytrain)

  # Log all parameter combinations and their mean test scores
  results = random_search.cv_results_

  for i in range(len(results["params"])):
    param_set = results["params"][i]
    mean_score = results["mean_test_score"][i]
    std_score = results["std_test_score"][i]

    # Log each combination as a separate MLflow run
    with mlflow.start_run(nested = True):
      mlflow.log_params(param_set)
      mlflow.log_metric("mean_test_score", mean_score)
      mlflow.log_metric("std_test_score", std_score)

  # Log best parameters separately in main run
  mlflow.log_params(random_search.best_params_)

  # Store and evaluate the best model
  best_model = random_search.best_estimator_
  print("Best params:", random_search.best_params_)

  classification_threshold = 0.45

  y_pred_train_proba = best_model.predict_proba(Xtrain)[:, 1]
  y_pred_train = (y_pred_train_proba >= classification_threshold).astype(int)

  y_pred_test_proba = best_model.predict_proba(Xtest)[:, 1]
  y_pred_test = (y_pred_test_proba >= classification_threshold).astype(int)

  train_report = classification_report(ytrain, y_pred_train, output_dict = True)
  test_report = classification_report(ytest, y_pred_test, output_dict = True)

  print(classification_report(ytest, y_pred_test))

  # Log the metrics for the best model
  mlflow.log_metrics({
      "train_accuracy": train_report["accuracy"],
      "train_precision": train_report["1"]["precision"],
      "train_recall": train_report["1"]["recall"],
      "train_f1-score": train_report["1"]["f1-score"],
      "test_accuracy": test_report["accuracy"],
      "test_precision": test_report["1"]["precision"],
      "test_recall": test_report["1"]["recall"],
      "test_f1-score": test_report["1"]["f1-score"]
  })

  # Save next to app.py so the Streamlit app can load it directly, and log
  # it as an MLflow artifact for traceability
  model_path = "tourism_project/deployment/best_tourism_package_model_v1.joblib"
  joblib.dump(best_model, model_path)
  mlflow.log_artifact(model_path, artifact_path = "model")
  print(f"Model saved to {model_path}")
