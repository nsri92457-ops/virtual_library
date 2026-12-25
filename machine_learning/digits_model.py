from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

data = load_digits()
x = data.data
y = data.target

x_train, x_test, y_train, y_test = train_test_split
      x, y, test_size=0.2, random_state=42

model = RandomForestClassifier(random_state=42)
model.fit(x_train, y_train)

predictions = model.predict(x_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

sample = x_test[0].reshape(1, -1)
predicted_digit = model.predict(sample)[0]
print("Predicted Digit:", predicted_digit)
print("Actual Digit:", y_test[0])
