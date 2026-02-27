import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = pd.read_csv("C:/Users/ultra/ML & AI/Capstone Project/glass.csv")

print(data.head())
print(data.info())

x = data[["RI","Na","Mg","Al","Si","K","Ca","Ba","Fe"]]
y = data["Type"]

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 40)

from sklearn.linear_model import LogisticRegression
LR = LogisticRegression()

LR.fit(x_train, y_train)

y_predict = LR.predict(x_test)

import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score

matrix = confusion_matrix(y_test, y_predict)
sns.heatmap(matrix, annot = True, fmt = "d" )

plt.title("Glass Types Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

accuracy = accuracy_score(y_test, y_predict)
accuracy = accuracy*100
print("accuracy=", accuracy)