
# import necessary library
import pandas as pd

# load the data
RAW_PATH = "tourism_project/data/tourism.csv"
df = pd.read_csv(RAW_PATH)

# list the categorical, numerical and target variables
categorical_variables = ["TypeofContact", "CityTier", "Occupation", "Gender", "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar", "MaritalStatus", "Passport", "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "Designation"]
numeric_variables = ["Age", "DurationOfPitch", "NumberOfTrips", "MonthlyIncome"]
target_col = "ProdTaken"

# validate that the expected columns are present before registering it
expected_columns = categorical_variables + numeric_variables + [target_col]

missing = [c for c in expected_columns if c not in df.columns]

if missing:
  raise ValueError(f"Dataset is missing expected columns: {missing}")

# print a short summary
print("Dataset registered successfully.")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("Columns:", list(df.columns))
print("ProdTaken distribution:")
print(df["ProdTaken"].value_counts())
