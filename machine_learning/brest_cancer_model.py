from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

#load new datasets
data = load_breast_cancer()
x,y = data.data, data.target

#split data for testing and training
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)

# train the model
model= DecisionTreeClassifier(random_state=42)
model.fit(x_train,y_train)

#Evaluate accuracy
prediction = model.predict(x_test)
print(f"model accuracy: {accuracy_score(y_test, prediction)* 100:2f}%")



