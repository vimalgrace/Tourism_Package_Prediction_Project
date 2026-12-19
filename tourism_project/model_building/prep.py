
# import necessary library
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the data
RAW_PATH = "tourism_project/data/tourism.csv"
df = pd.read_csv(RAW_PATH)

# list the categorical, numerical and target variables
categorical_variables = ["TypeofContact", "CityTier", "Occupation", "Gender", "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar", "MaritalStatus", "Passport", "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "Designation"]
numeric_variables = ["Age", "DurationOfPitch", "NumberOfTrips", "MonthlyIncome"]
target_col = "ProdTaken"

# clean the data
df["Gender"] = df["Gender"].replace("Fe Male", "Female")
df["MaritalStatus"] = df["MaritalStatus"].replace("Single", "Unmarried")

# extract only the required columns
df_new = df[categorical_variables + numeric_variables + [target_col]]

# separate the data into X and y
X = df_new.drop(columns = ["ProdTaken"])
y = df_new["ProdTaken"]

# split the data into training and testing sets
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size = 0.3, random_state = 42, stratify = y
)

# save the data locally
Xtrain.to_csv("Xtrain.csv", index = False)
Xtest.to_csv("Xtest.csv", index = False)
ytrain.to_csv("ytrain.csv", index = False)
ytest.to_csv("ytest.csv", index = False)

print("Data prepared: train/test splits written.")
