import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report

data = fetch_openml("titanic", version=1, as_frame=True, parser="auto")
df = data.frame[["pclass", "age", "sibsp", "parch", "fare", "survived"]].copy()

for col in ["pclass", "age", "sibsp", "parch", "fare", "survived"]:
    df[col] = pd.to_numeric(df[col],errors="coerce")


df = df.dropna()
x = df[["pclass", "age", "sibsp", "parch", "fare"]]
y = df["survived"]


x_train, x_test, y_train, y_test = train_test_split(
    x,y, test_size= 0.2, random_state= 42
)

model = GradientBoostingClassifier(random_state=42)
model.fit(x_train, y_train)

y_pred = model.predict(x_test)
print(f"Accuracy: {accuracy_score(y_test,y_pred):.2f}")
print("\nclassification report:\n", classification_report(y_test, y_pred))
