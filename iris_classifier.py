# Iris Classifier using K-Nearest Neighbors (KNN)

# Import necessary libraries

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import pandas as pd 
import joblib
import os

#Load the Iris dataset and create a DataFrame for better visualization and understanding of the data.

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target

#Split the dataset into training and testing sets, with 80% of the data used for training and 20% for testing.

X = iris.data
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Scale the features using StandardScaler to improve the performance of the KNN algorithm.

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#Train the KNN model with the training data and make predictions on the test set. Finally, evaluate the model's accuracy and save both the trained model and the scaler for future use.

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train_scaled, y_train)

#Predict the labels for the test set and calculate the accuracy of the model.

y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model accuracy: {accuracy * 100:.2f}%")

#Save model and scaler

os.makedirs('models', exist_ok=True)

joblib.dump(model, 'models/iris_knn_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
print("Model and scaler saved successfully to 'models/' folder.")