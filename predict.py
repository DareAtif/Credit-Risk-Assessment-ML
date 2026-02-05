import pickle
import numpy as pd

# Load the saved model
model = pickle.load(open("best_model.pkl", "rb"))

# Example applicant

income = float(input("Enter applicant's income: "))
credit_history = float(input("Enter applicant's credit history (1 for good, 0 for bad): "))
debt_ratio = float(input("Enter applicant's debt-to-income ratio: "))
loan_amount = float(input("Enter loan amount: "))
employment_years = float(input("Enter years of employment: "))
age = int(input("Enter applicant's age: "))


data = np.array([[income, credit_history, debt_ratio, loan_amount, employment_years, age]])

prediction = model.predict(data)


if prediction[0] == 1:
    print("The applicant is likely to repay the loan.")
else:
    print("The applicant is likely to default on the loan.")


