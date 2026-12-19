import os
import streamlit as st
import pandas as pd
import joblib

model_path = os.path.join(os.path.dirname(__file__), "best_tourism_package_model_v1.joblib")
model = joblib.load(model_path)

st.title("Tourism Package Prediction App")
st.write("""
This appication predicts the likelihood of purchasing the Wellness Tourism Package based on the customer and their interaction data.
Enter the details below to get a prediction.
""")



Age = st.number_input("Age Of the Customer", min_value = 18, max_value = 100, value = 30, step = 1)
TypeofContact = st.selectbox("Type of Contact", options = ["Self Enquiry", "Company Invited"])
CityTier = st.selectbox("City Tier", options = ["1", "2", "3"])
Occupation = st.selectbox("Occupation", options = ["Salaried", "Small Business", "Large Business", "Free Lancer"])
Gender = st.selectbox("Gender", options = ["Male", "Female"])
NumberOfPersonVisiting = st.selectbox("Number Of Persons Visiting", options = ["1", "2", "3", "4", "5"])
NumberOfFollowups = st.selectbox("Number Of Followups", options = ["1", "2", "3", "4", "5", "6"])
ProductPitched = st.selectbox("Product Pitched", options = ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])
PreferredPropertyStar = st.selectbox("Preferred Property Star", options = ["3", "4", "5"])
MaritalStatus = st.selectbox("Marital Status", options = ["Married", "Unmarried", "Divorced"])

# need to convert back
Passport = st.selectbox("Passport Available", options = ["Yes", "No"])

PitchSatisfactionScore = st.selectbox("Pitch Satisfaction Score", options = ["1", "2", "3", "4", "5"])

# need to convert back
OwnCar = st.selectbox("Car Available", options = ["Yes", "No"])

NumberOfChildrenVisiting = st.selectbox("Number Of Children Visiting", options = ["0", "1", "2", "3"])

Designation = st.selectbox("Designation", options = ["Executive", "Manager", "Senior Manager", "AVP", "VP"])


DurationOfPitch = st.number_input("Duration Of Pitch", value = 15.5)
NumberOfTrips = st.number_input("Number Of Trips", value = 3)
MonthlyIncome = st.number_input("Monthly Income", value = 23178)


Passport = "1" if Passport == "Yes" else "0"
OwnCar = "1" if OwnCar == "Yes" else "0"


categorical_variables = ["TypeofContact", "CityTier", "Occupation", "Gender", "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar", "MaritalStatus", "Passport", "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "Designation"]
numeric_variables = ["Age", "DurationOfPitch", "NumberOfTrips", "MonthlyIncome"]
target_col = "ProdTaken"


input_data = pd.DataFrame([{
    "Age": Age,
    "TypeofContact": TypeofContact,
    "CityTier": CityTier,
    "Occupation": Occupation,
    "Gender": Gender,
    "NumberOfPersonVisiting": NumberOfPersonVisiting,
    "NumberOfFollowups": NumberOfFollowups,
    "ProductPitched": ProductPitched,
    "PreferredPropertyStar": PreferredPropertyStar,
    "MaritalStatus": MaritalStatus,
    "Passport": Passport,
    "PitchSatisfactionScore": PitchSatisfactionScore,
    "OwnCar": OwnCar,
    "NumberOfChildrenVisiting": NumberOfChildrenVisiting,
    "Designation": Designation,
    "DurationOfPitch": DurationOfPitch,
    "NumberOfTrips": NumberOfTrips,
    "MonthlyIncome": MonthlyIncome
}])
    



for col in categorical_variables:
  input_data[col] = input_data[col].astype(object)

for col in numeric_variables:
  input_data[col] = input_data[col].astype(float)

input_data[target_col] = input_data[target_col].astype(int)


if st.button("Predict Likelihood"):
  prediction = model.predict(input_data)[0]
  result = "Customer will purchase the Wellness Tourism Package" if prediction == 1 else "Customer will not purchase the Wellness Tourism Package"
  st.subheader("Prediction Result:")
  st.success(result)
