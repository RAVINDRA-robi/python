import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE


df = pd.read_csv("C:/Users/ravin/OneDrive/Desktop/project/investment_dataset_2(in) (1).csv")

risk_encoder = LabelEncoder()
duration_encoder = LabelEncoder()
goal_encoder = LabelEncoder()
invest_encoder = LabelEncoder()
emp_encoder = LabelEncoder()

df["risk"] = risk_encoder.fit_transform(df["risk"])
df["duration"] = duration_encoder.fit_transform(df["duration"])
df["goal"] = goal_encoder.fit_transform(df["goal"])
df["employment_status"] = emp_encoder.fit_transform(df["employment_status"])
df["best_investment"] = invest_encoder.fit_transform(df["best_investment"])


X = df[["age", "employment_status", "income", "savings", "risk", "duration", "goal"]]
y = df["best_investment"]

sm = SMOTE(random_state=42)
X_bal, y_bal = sm.fit_resample(X, y)

scaler = StandardScaler()
X_bal = scaler.fit_transform(X_bal)

X_train, X_test, y_train, y_test = train_test_split(X_bal, y_bal, test_size=0.2, random_state=42)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred) * 100

print("\nEnter User Details to Get Investment Recommendation:")

age = float(input("Age: "))
income = float(input("Annual Income: "))
savings = float(input("Savings: "))

emp_input = input("Employment Status (Employed / Self-employed / Unemployed / Student): ").strip().lower()
emp_map = {
    "employed": "Employed",
    "self employed": "Self employed",
    "self-employed": "Self employed",
    "unemployed": "Unemployed",
    "student": "Student"
}
emp_clean = emp_map.get(emp_input, "Employed")

risk_input = input("Risk (low/medium/high): ").lower()
duration_input = input("Duration (short/medium/long): ").lower()
goal_input = input("Goal (safety/wealth/growth): ").lower()

emp_value = emp_encoder.transform([emp_clean])[0]
risk_value = risk_encoder.transform([risk_input])[0]
duration_value = duration_encoder.transform([duration_input])[0]
goal_value = goal_encoder.transform([goal_input])[0]

user_data = scaler.transform([[age, emp_value, income, savings, risk_value, duration_value, goal_value]])

prediction = model.predict(user_data)
investment = invest_encoder.inverse_transform(prediction)

print("\n---------------------------------------")
print(f" Recommended Investment: {investment[0]}")
print(" Model Used: Random Forest with SMOTE")
print(f" Model Accuracy: {accuracy:.2f}%")
print("---------------------------------------")



