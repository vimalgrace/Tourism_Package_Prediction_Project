
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = "tourism_project/data/tourism.csv"

df = pd.read_csv(RAW_PATH)

categorical_variables = ["TypeofContact", "CityTier", "Occupation", "Gender", "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar", "MaritalStatus", "Passport", "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "Designation"]
numeric_variables = ["Age", "DurationOfPitch", "NumberOfTrips", "MonthlyIncome"]
target_col = "ProdTaken"

# while saving as .csv the type of the data is not preserving.
# We have to change the type again while loading the model

# for col in categorical_variables:
#   df[col] = df[col].astype(object)

# for col in numeric_variables:
#   df[col] = df[col].astype(float)


df["Gender"] = df["Gender"].replace("Fe Male", "Female")
df["MaritalStatus"] = df["MaritalStatus"].replace("Single", "Unmarried")

df_new = df[categorical_variables + numeric_variables + [target_col]]

X = df_new.drop(columns = ["ProdTaken"])
y = df_new["ProdTaken"]



Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size = 0.3, random_state = 42, stratify = y
)

Xtrain.to_csv("Xtrain.csv", index = False)
Xtest.to_csv("Xtest.csv", index = False)
ytrain.to_csv("ytrain.csv", index = False)
ytest.to_csv("ytest.csv", index = False)

print("Data prepared: train/test splits written.")
