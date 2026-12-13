# -*- coding: utf-8 -*-

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
file_path = "https://github.com/agentbarua97-prog/Durgesh62/blob/main/student_data.csv"  # correct file path

df = pd.read_csv(file_path)

# Features and Target
features = [
    "Study_Hours",
    "Attendance",
    "Assignment_Score",
    "CGPA_3"
]

target = "Final_Result"

# Check columns existence
missing_cols = [col for col in features + [target] if col not in df.columns]

if missing_cols:
    raise ValueError(f"Missing columns in dataset: {missing_cols}")

X = df[features]
y = df[target]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create Pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

# Train Model
pipeline.fit(X_train, y_train)

# Prediction
predictions = pipeline.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:\n")
print(classification_report(y_test, predictions))

# Save Model
joblib.dump(pipeline, "student_result_model.joblib")
print("\nModel saved successfully!")

# Load Model
loaded_model = joblib.load("student_result_model.joblib")
print("Model loaded successfully!")

# Test loaded model
loaded_predictions = loaded_model.predict(X_test)

print("\nFirst 10 Predictions:")
print(loaded_predictions[:10])

# Example Prediction
new_student = pd.DataFrame({
    "Study_Hours": [6],
    "Attendance": [85],
    "Assignment_Score": [78],
    "CGPA_3": [7.5]
})

result = loaded_model.predict(new_student)

print("\nPrediction for New Student:")
print(result)

# Download model in Colab
try:
    from google.colab import files
    files.download("student_result_model.joblib")
except Exception as e:
    print("Download skipped:", e)
