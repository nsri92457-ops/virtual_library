from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_absolute_error , r2_score
from sklearn.model_selection import train_test_split

data = load_diabetes()
x = data.data
y = data.target

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(x_train,y_train)

predictions = model.predict(x_test)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
print(f"Mean Absolute Error: {mae:.2f}")
print(f"R2 score: {r2: .2f}")

sample = x_test[0].reshape(1,-1)
predictions_score = model.predict(sample)[0]
print(f"predicted progression score: {predictions_score:.2f}")
print(f"Actual score: {y_test[0]:.2f}")

