# Student Performance Prediction using Linear Regression

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Sample Dataset
data = {
    'Study_Hours': [2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    'Attendance': [60, 65, 70, 75, 80, 85, 90, 92, 95, 98],
    'Previous_Score': [50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
    'Final_Score': [52, 58, 63, 68, 74, 79, 84, 88, 93, 97]
}

# Create DataFrame
df = pd.DataFrame(data)

# Features and Target
X = df[['Study_Hours', 'Attendance', 'Previous_Score']]
y = df['Final_Score']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Test Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nModel Evaluation")
print("-" * 30)
print("Mean Absolute Error:", round(mean_absolute_error(y_test, y_pred), 2))
print("R² Score:", round(r2_score(y_test, y_pred), 4))

# User Input
print("\nEnter Student Details")
study_hours = float(input("Enter Study Hours: "))
attendance = float(input("Enter Attendance (%): "))
previous_score = float(input("Enter Previous Score: "))

# Create DataFrame for Prediction (removes warning)
new_data = pd.DataFrame({
    'Study_Hours': [study_hours],
    'Attendance': [attendance],
    'Previous_Score': [previous_score]
})

# Predict
predicted_score = model.predict(new_data)

print("\nPrediction Result")
print("-" * 30)
print(f"Predicted Final Score: {predicted_score[0]:.2f}")