import pandas as pd
import xgboost as xgb
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import(accuracy_score , confusion_matrix, classification_report)
from xgboost import XGBClassifier
import os
os.environ["PATH"] += os.pathsep + r"C:\\Program Files\\Graphviz\\bin"

#Loading the dataset
data = pd.read_csv('C:\\Coding\\Machine-Learning-From-Scratch-\\Algorithms\\Supervised\\10_XG Boost\\Wholesale-customers-data.csv')
print(data.head())
print(data.describe())

#Splitting the dataset into features and target variable
x = data.drop(['Channel'], axis =1)
y = data["Channel"].map({1: 1, 2: 0})

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.3,random_state=42,stratify=y)

#Training the model
xgb_model = XGBClassifier(objective='binary:logistic', n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

#Fitting the model
xgb_model.fit(x_train,y_train)

#Making predictions
y_pred = xgb_model.predict(x_test)

#Evaluating the model
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

#Visualizing Important Features
import matplotlib.pyplot as plt

xgb.plot_importance(xgb_model)
xgb.plot_tree(xgb_model, tree_idx=0)
plt.figure(figsize=(10, 8))
plt.show()