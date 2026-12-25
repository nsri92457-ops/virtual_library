from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

data = fetch_california_housing()
x = data.data
y = data.target

x_train, x_test, y_train, y_test = train_test_split(
  x,y, test_size= 0.2, random_state= 42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(x_train, y_train)

predictions = model.predict(x_test)
r2 = r2_score(y_test,predictions)
mse = mean_squared_error(y_test, predictions)

print(f"R2 scorce (Accuracy-like metrics): {r2:.2f}")
print(f"Mean Squared Error: {mse:.2f}")


