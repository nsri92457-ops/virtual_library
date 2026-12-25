from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# 1. Load sample dataset
data = load_iris()
X = data.data  # Features
y = data.target  # Labels

# 2. Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Initialize and train the model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# 4. Test the model on unseen data
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Model Accuracy: {accuracy * 100:.2f}%")

# 5. Predict on new unseen data
new_flower = [[5.1, 3.5, 1.4, 0.2]]
prediction = model.predict(new_flower)
predicted_species = data.target_names[prediction[0]]

print(f"Predicted Species: {predicted_species}")

import joblib

# Save the trained model to your machine_learning folder
joblib.dump(model, "machine_learning/iris_model.pkl")
print("Model saved successfully!")

# Later, load it anytime with:
# loaded_model = joblib.load("machine_learning/iris_model.pkl")

