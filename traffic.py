import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score,  confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv('traffic_sample_data.csv')

# Convert 'traffic' to binary (1=Traffic, 0=NoTraffic)
df['traffic'] = df['traffic'].map({'Traffic': 1, 'NoTraffic': 0})

# Extract useful temporal features
df['dateTime'] = pd.to_datetime(df['dateTime'])
df['hour'] = df['dateTime'].dt.hour
df['month'] = df['dateTime'].dt.month

# Encode categorical features
label_encoders = {}
categorical_cols = ['day_of_week', 'weather', 'special_event', 'location']

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le  # Save encoders for later use

# Define features (X) and target (y)
X = df.drop(['traffic', 'dateTime'], axis=1)
y = df['traffic']

# 5-fold Cross Validation

# model = RandomForestClassifier()
model = DecisionTreeClassifier()

cv_scores = cross_val_score(model, X, y, cv=10, scoring='accuracy')

print("Cross-Validation Accuracy Scores:", cv_scores)
print(f"Mean CV Accuracy: {cv_scores.mean():.2f} (±{cv_scores.std():.2f})")

# Traffic by hour
plt.figure(figsize=(10, 4))
sns.barplot(x='hour', y='traffic', data=df)
plt.title("Traffic Frequency by Hour")
plt.show()

# Traffic by weather
plt.figure(figsize=(8, 4))
sns.countplot(x='weather', hue='traffic', data=df)
plt.title("Traffic vs. Weather")
plt.show()

# model = RandomForestClassifier(random_state=42)
model=DecisionTreeClassifier()

model.fit(X, y)

# Evaluate
y_pred = model.predict(X)

print("Accuracy:", accuracy_score(y, y_pred))
print(classification_report(y, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y, y_pred))

def predict_traffic(input_features):
    try:
        input_df = pd.DataFrame([input_features])
        for col in categorical_cols:
            input_df[col] = input_df[col].astype(str)
            
            # Find unseen labels
            unseen_mask = ~input_df[col].isin(label_encoders[col].classes_)
            
            # Replace unseen labels with the most common category
            if unseen_mask.any():
                most_common = label_encoders[col].classes_[0]
                input_df.loc[unseen_mask, col] = most_common
            
            input_df[col] = label_encoders[col].transform(input_df[col])
        
        # Ensure correct feature order
        input_df = input_df[X.columns]
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        return "Traffic" if prediction == 1 else "NoTraffic"
    
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        return "Error in prediction"

# User Input
input_data = {
    'day_of_week': "Sunday",
    'is_weekend': 1,
    'weather': "Rainy",
    'special_event': "None",
    'location': "Residential Area",
    'hour': 14,  # 2 PM
    'month': 4    # April
}

# Predict
print(predict_traffic(input_data))  # Output: "Traffic" or "NoTraffic"
