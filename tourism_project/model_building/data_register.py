

import pandas as pd

RAW_PATH = "tourism_project/data/tourism.csv"

df = pd.read_csv(RAW_PATH)


categorical_variables = ["ProdTaken", "TypeofContact", "CityTier", "Occupation", "Gender", "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar", "MaritalStatus", "Passport", "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "Designation"]
numeric_variables = ["Age", "DurationOfPitch", "NumberOfTrips", "MonthlyIncome"]


expected_columns = categorical_variables + numeric_variables

missing = [c for c in expected_columns if c not in df.columns]

if missing:
  raise ValueError(f"Dataset is missing expected columns: {missing}")

print("Dataset registered successfully.")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("Columns:", list(df.columns))
print("ProdTaken distribution:")
print(df["ProdTaken"].value_counts())
