import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data = fetch_openml(name="lung-cancer", version=1, as_frame=True, parser="auto")
df = data.frame.dropna()

x = pd.get_dummies(df.iloc[:, :-1])
y = df.iloc[:, -1]

x_train, x_test, y_train, y_test = train_test_split(
    x,y, test_size = 0.2, random_state = 42
)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(x_train_scaled, y_train)

y_pred = model.predict(x_test_scaled)
print("Lung Cancer Model Accuracy:", accuracy_score(y_test, y_pred))