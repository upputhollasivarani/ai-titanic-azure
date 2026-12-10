
import pandas as pd
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load Titanic dataset
df = sns.load_dataset("titanic")

# Select features
features = [
    "pclass",
    "age",
    "sibsp",
    "parch",
    "fare",
    "adult_male",
    "alone",
    "sex_male",
    "embarked_Q",
    "embarked_S",
    "who_man",
    "who_woman"
]

# Feature engineering
df["sex_male"] = (df["sex"] == "male").astype(int)
df["embarked_Q"] = (df["embarked"] == "Q").astype(int)
df["embarked_S"] = (df["embarked"] == "S").astype(int)
df["who_man"] = (df["who"] == "man").astype(int)
df["who_woman"] = (df["who"] == "woman").astype(int)

# Fill missing values
df["age"] = df["age"].fillna(df["age"].median())
df["fare"] = df["fare"].fillna(df["fare"].median())

# Prepare X and y
X = df[features]
y = df["survived"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Check accuracy
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

# Save model and features
joblib.dump(model, "titanic_model.pk1")
joblib.dump(features, "model_features.pk1")

print("Model trained and saved successfully!")
