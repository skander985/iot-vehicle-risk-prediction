# # Run this once to train and save the model
# import pandas as pd
# import numpy as np
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score
# from sklearn.preprocessing import LabelEncoder
# import joblib
# import os

# # Load US Accidents dataset (download as 'us_accidents.csv' from Kaggle)
# df = pd.read_csv('us_accidents.csv', low_memory=False)
# print(f"Dataset loaded: {df.shape[0]} rows")

# # Preprocess: Convert Temperature(F) to C, handle NaNs, focus on relevant columns
# df = df.dropna(subset=['Temperature(F)', 'Humidity(%)', 'Start_Lat', 'Start_Lng', 'Severity'])
# df['Temperature(C)'] = (df['Temperature(F)'] - 32) * 5/9
# df['high_risk'] = (df['Severity'] >= 3).astype(int)  # High risk if severity 3 or 4

# # Features: temp (C), hum (%), lat, lng
# X = df[['Temperature(C)', 'Humidity(%)', 'Start_Lat', 'Start_Lng']].values
# y = df['high_risk'].values

# # Sample for faster training (full dataset optional)
# X = X[:100000]
# y = y[:100000]

# # Train-test split
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # Train Random Forest model
# model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
# model.fit(X_train, y_train)

# # Evaluate
# y_pred = model.predict(X_test)
# print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")

# # Save model
# joblib.dump(model, 'risk_model.pkl')
# print("Model saved as 'risk_model.pkl'")

# # Also save the full accidents data for zone queries (pickled for efficiency)
# accidents_df = df[['Start_Lat', 'Start_Lng', 'Severity', 'Temperature(C)', 'Humidity(%)']].dropna()
# joblib.dump(accidents_df, 'accidents_data.pkl')
# print("Accidents data saved as 'accidents_data.pkl'")
# Run this once to train and save the model (GPU accelerated)
# import pandas as pd
# import numpy as np
# import os
# import joblib

# # cuML for GPU Random Forest
# from cuml.ensemble import RandomForestClassifier as cuRF
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score

# # ------------------------
# # Load US Accidents dataset
# # ------------------------
# df = pd.read_csv('us_accidents.csv', low_memory=False)
# print(f"Dataset loaded: {df.shape[0]} rows")

# # ------------------------
# # Preprocess
# # ------------------------
# # Drop rows with missing critical columns
# df = df.dropna(subset=['Temperature(F)', 'Humidity(%)', 'Start_Lat', 'Start_Lng', 'Severity'])

# # Convert temperature to Celsius
# df['Temperature(C)'] = (df['Temperature(F)'] - 32) * 5/9

# # Define high risk: Severity 3 or 4
# df['high_risk'] = (df['Severity'] >= 3).astype(np.int32)

# # Features and target
# X = df[['Temperature(C)', 'Humidity(%)', 'Start_Lat', 'Start_Lng']].values.astype(np.float32)
# y = df['high_risk'].values.astype(np.int32)

# # Optional: sample for faster training
# X = X[:100000]
# y = y[:100000]

# # ------------------------
# # Train-test split
# # ------------------------
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # ------------------------
# # Train GPU Random Forest
# # ------------------------
# model = cuRF(n_estimators=100, max_depth=16, random_state=42)  # max_depth optional
# model.fit(X_train, y_train)

# # ------------------------
# # Evaluate
# # ------------------------
# y_pred = model.predict(X_test)
# y_pred = y_pred.get() if hasattr(y_pred, 'get') else y_pred  # cuML returns GPU array
# print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")

# # ------------------------
# # Save model
# # ------------------------
# # Note: cuML models can be saved with joblib
# joblib.dump(model, 'risk_model_gpu.pkl')
# print("GPU model saved as 'risk_model_gpu.pkl'")

# # Save accidents data for zone queries
# accidents_df = df[['Start_Lat', 'Start_Lng', 'Severity', 'Temperature(C)', 'Humidity(%)']].dropna()
# joblib.dump(accidents_df, 'accidents_data.pkl')
# print("Accidents data saved as 'accidents_data.pkl'")
import pandas as pd
import numpy as np
import os
import joblib

# CPU Random Forest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ------------------------
# Load US Accidents dataset
# ------------------------
df = pd.read_csv('us_accidents.csv', low_memory=False)
print(f"Dataset loaded: {df.shape[0]} rows")

# ------------------------
# Preprocess
# ------------------------
# Drop rows with missing critical columns
df = df.dropna(subset=['Temperature(F)', 'Humidity(%)', 'Start_Lat', 'Start_Lng', 'Severity'])

# Convert temperature to Celsius
df['Temperature(C)'] = (df['Temperature(F)'] - 32) * 5/9

# Define high risk: Severity 3 or 4
df['high_risk'] = (df['Severity'] >= 3).astype(np.int32)

# Features and target
X = df[['Temperature(C)', 'Humidity(%)', 'Start_Lat', 'Start_Lng']].values.astype(np.float32)
y = df['high_risk'].values.astype(np.int32)

# # Optional: sample for faster training
# X = X[:100000]
# y = y[:100000]

# ------------------------
# Train-test split
# ------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ------------------------
# Train CPU Random Forest
# ------------------------
model = RandomForestClassifier(n_estimators=100, max_depth=16, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# ------------------------
# Evaluate
# ------------------------
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")

# ------------------------
# Save model
# ------------------------
joblib.dump(model, 'risk_model_cpu.pkl')
print("CPU model saved as 'risk_model_cpu.pkl'")

# Save accidents data for zone queries
accidents_df = df[['Start_Lat', 'Start_Lng', 'Severity', 'Temperature(C)', 'Humidity(%)']].dropna()
joblib.dump(accidents_df, 'accidents_data.pkl')
print("Accidents data saved as 'accidents_data.pkl'")

