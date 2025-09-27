Customer Churn Prediction using Artificial Neural Networks (ANN)
This project aims to predict customer churn for a banking institution using an Artificial Neural Network (ANN) built with TensorFlow and Keras. The model analyzes customer data to predict whether a customer is likely to leave the bank.

Table of Contents
Project Overview
Dataset
Dependencies
Methodology
    1. Data Preprocessing
    2. Model Architecture
    3. Training and Evaluation
Results
How to Run

Project Overview
Customer churn is a significant challenge for businesses. Predicting which customers are at high risk of churning allows the business to take proactive measures to retain them. This project implements a deep learning model to tackle this binary classification problem.

The workflow involves:
Loading and cleaning the customer dataset.
Preprocessing the data by encoding categorical variables and scaling numerical features.
Building, compiling, and training a Sequential ANN model.
Evaluating the model's performance on a held-out test set.
Visualizing the training progress.

Dataset
The project uses the Churn_Modelling.csv dataset. This dataset contains information about bank customers.
Features Used: CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary.
Target Variable: Exited (1 if the customer churned, 0 otherwise).
Dropped Columns: RowNumber, CustomerId, Surname (as they are not relevant for prediction).

Dependencies
The following Python libraries are required to run the project:
pandas
numpy
scikit-learn
tensorflow
matplotlib

You can install them using pip:
pip install pandas numpy scikit-learn tensorflow matplotlib

Methodology
1. Data Preprocessing
Before feeding the data into the neural network, several preprocessing steps are performed:
Handling Categorical Data: The Geography and Gender columns are converted into numerical format using one-hot encoding (pd.get_dummies). drop_first=True is used to avoid multicollinearity.
Train-Test Split: The dataset is split into training (80%) and testing (20%) sets.
Feature Scaling: The features are scaled using StandardScaler from scikit-learn. Scaling is crucial for neural networks as it helps the model converge faster and perform better by ensuring that all features have a similar scale.

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Splitting the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

2. Model Architecture
An ANN is constructed using the Keras Sequential API. The architecture is as follows:

Input Layer: An input layer that expects 11 features.
Hidden Layers: Two dense hidden layers, each with 11 neurons and the Rectified Linear Unit (relu) activation function.
Output Layer: A single neuron output layer with a sigmoid activation function. The sigmoid function outputs a probability between 0 and 1, which is ideal for binary classification.

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input

model = Sequential()
model.add(Input(shape=(11,)))
model.add(Dense(11, activation='relu')) # Hidden Layer 1
model.add(Dense(11, activation='relu')) # Hidden Layer 2
model.add(Dense(1, activation='sigmoid')) # Output Layer

model.summary()

3. Training and Evaluation
Compilation: The model is compiled with the Adam optimizer and binary_crossentropy loss function, which is standard for binary classification problems. accuracy is tracked as a performance metric.
Training: The model is trained for 100 epochs on the scaled training data. A validation_split of 0.2 is used to evaluate the model's performance on a portion of the training data at the end of each epoch, which helps in monitoring for overfitting.
model.compile(loss='binary_crossentropy', optimizer='Adam', metrics=['accuracy'])
history = model.fit(X_train_scaled, y_train, epochs=100, validation_split=0.2)
Prediction: The trained model predicts churn probabilities on the test set. These probabilities are converted to binary outcomes (0 or 1) by applying a 0.5 threshold.

y_log = model.predict(X_test_scaled)
y_pred = np.where(y_log > 0.5, 1, 0)

Results
The model's performance is evaluated using the accuracy score on the test data. The training history also provides insights into the model's learning process over the 100 epochs.
Accuracy: The final accuracy on the test set is calculated.
from sklearn.metrics import accuracy_score
print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
Training Visualization: The history object obtained from the fit method can be used to plot the model's training and validation accuracy and loss over epochs.

Loss Curve

import matplotlib.pyplot as plt
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.legend()
plt.show()

Accuracy Curve

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.legend()
plt.show()

How to Run

Clone this repository.
Make sure you have all the dependencies installed.
Place the Churn_Modelling.csv file in the same directory as your script or update the file path in the script.
Run the Python script.
