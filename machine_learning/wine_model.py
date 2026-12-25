import joblib
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# load data sets
wine = load_wine()
x,y = wine.data, wine.target

#split data for testing and traning
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size= 0.2, random_state=42)

# train the model
model = RandomForestClassifier(random_state=42)
model.fit(x_train,y_train)

#check accuracy
y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"model Accuracy: {accuracy*100:.2f}%")

#prdict sample
sample_wine = [x_test[0]]
prediction = model.predict(sample_wine)
predict_class = wine.target_names[prediction[0]]
print(f"predicted wine class:{predict_class}")

#save train model inside machine learning 
joblib.dump(model, "machine_learning/wine_model.py")
print("model saved succesfully!")
