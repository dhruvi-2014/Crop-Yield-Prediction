import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Load dataset
data = pd.read_csv("dataset.csv")

# Convert categorical columns into numbers
data = pd.get_dummies(data)

# Split features and target
X = data.drop("Yield_tons_per_hectare", axis=1)
y = data["Yield_tons_per_hectare"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Create model (FAST version)
model = RandomForestRegressor(n_estimators=10, max_depth=5)

print("Training started...")
model.fit(X_train, y_train)
print("Training finished!")

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model trained successfully!")