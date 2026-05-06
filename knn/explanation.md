# K-Nearest Neighbors (KNN) Algorithm

> Written for MSDS (Master of Science in Data Science) Coursework — March 7, 2025
> Implemented entirely from scratch using NumPy, without any ML libraries for the core algorithm.

**Dataset:** Pima Indians Diabetes Database (`diabetes.csv`) — 768 samples, 9 columns

---

## Table of Contents

1. [About the Dataset](#1-about-the-dataset)
2. [Building the KNN Classifier](#2-building-the-knn-classifier)
3. [Data Import and Preprocessing](#3-data-import-and-preprocessing)
4. [Finding the Best k](#4-finding-the-best-k)
5. [Visualization](#5-visualization)

---

## 1. About the Dataset

This dataset comes from the National Institute of Diabetes and Digestive and Kidney Diseases. It is used to predict whether a patient has diabetes based on medical test results. The data includes only Pima Indian women who are at least 21 years old.

| # | Feature | Description |
|---|---------|-------------|
| 1 | Pregnancies | Number of times pregnant |
| 2 | Glucose | Plasma glucose concentration (2-hour OGTT) |
| 3 | BloodPressure | Diastolic blood pressure (mm Hg) |
| 4 | SkinThickness | Triceps skin fold thickness (mm) |
| 5 | Insulin | 2-Hour serum insulin (mu U/ml) |
| 6 | BMI | Body mass index (kg/m²) |
| 7 | DiabetesPedigreeFunction | Genetic risk indicator |
| 8 | Age | Age (years) |
| 9 | Outcome | 0 = No Diabetes, 1 = Diabetes |

- **Features:** Columns 1–8
- **Target:** Column 9

---

## 2. Building the KNN Classifier

Firstly, I built a `KNN_Classifier` class in Python. This class includes 3 main methods:

1. **Distance Calculation:** The `get_distance_metric` method handles calculating the distance between data points using either Euclidean or Manhattan distance (currently tested with Euclidean).
2. **Neighbor Selection:** The `nearest_neighbors` method finds the k closest neighbors to a given data point based on the chosen distance metric.
3. **Prediction:** The `predict` method determines the class of a data point by taking a majority vote among its neighbors' classes.

```python
import numpy as np
import statistics

class KNN_Classifier():
  # initiating the parameters
  def __init__(self, distance_metric):
    self.distance_metric = distance_metric

  # getting the distance metric
  def get_distance_metric(self, training_data_point, test_data_point):
    if (self.distance_metric == 'euclidean'):
      dist = 0
      for i in range (len(training_data_point)-1):
        dist = dist + (training_data_point[i] - test_data_point[i])**2
      euclidean_dist = np.sqrt(dist)
      return euclidean_dist

    elif (self.get_distance_metric == 'manhattan'):
      dist = 0
      for i in range (len(training_data_point)-1):
        dist = dist + abs(training_data_point[i] - test_data_point[i])
      manhattan_dist = dist
      return manhattan_dist

  # getting the nearest neighbors
  def nearest_neighbors(self, X_train, test_data, k):
    distance_list = []
    for training_data in X_train:
      distance = self.get_distance_metric(training_data, test_data)
      distance_list.append((training_data, distance))

    distance_list.sort(key=lambda x:x[1])

    neighbors_list = []
    for j in range(k):
      neighbors_list.append(distance_list[j][0])
    return neighbors_list

  # predict the class of new data point
  def predict(self, X_train, test_data, k):
    neighbors = self.nearest_neighbors(X_train, test_data, k)
    label = []
    for data in neighbors:
      label.append(data[-1])
    predicted_class = statistics.mode(label) #find the majority
    return predicted_class

  # predict the class for all data points in X_test
  def predict_set(self, X_train, X_test, k):
    y_pred = []
    for test_data_point in X_test:
      prediction = self.predict(X_train, test_data_point, k)
      y_pred.append(prediction)
    return y_pred
```

---

## 3. Data Import and Preprocessing

After building my KNN class, I imported the dataset. I used Google Colab, so I uploaded the dataset to Google Drive first and mounted it to the project. I also used necessary libraries such as Pandas, NumPy, Sklearn, and Matplotlib.

```python
# import csv data to project
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

file_path = '/content/drive/MyDrive/07_Python/diabetes.csv'
df = pd.read_csv(file_path)
```

For data preprocessing, I separated the dataset into features and targets. I converted the DataFrame to NumPy arrays for further calculation. The dataset was split into 80% (train) and 20% (test) using Sklearn. As an additional step, I combined `X_train` (features) and `Y_train` (targets) because the `predict` method needs combined train data.

```python
# seperate features and targets
X = df.drop(df.columns[-1], axis=1)
Y = df[df.columns[-1]]

# convert the dataframe to numpy array
X = X.to_numpy()
Y = Y.to_numpy()

# train test split 80% train and 20% test
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=2)

# combine X_train and Y_train because "predict function" need combined train (features and targets)
X_train = np.insert(X_train, X_train.shape[1], Y_train, axis=1)
```

---

## 4. Finding the Best k

After applying the created KNN classifier, prediction results are out based on different k values.

```python
# find the prediction accuracies for all k values 1, 2, 3, 4, 5
k_values = [1, 2, 3, 4, 5]
accuracies = []
for k in k_values:
  classifier = KNN_Classifier(distance_metric = 'euclidean')
  y_pred = classifier.predict_set(X_train, X_test, k)
  accuracy = accuracy_score(Y_test, y_pred)
  accuracies.append(accuracy)
  print(f"k = {k}: Accuracy = {accuracies[k-1]}")
```

```
k = 1: Accuracy = 0.6753246753246753
k = 2: Accuracy = 0.6753246753246753
k = 3: Accuracy = 0.6818181818181818
k = 4: Accuracy = 0.6883116883116883
k = 5: Accuracy = 0.7272727272727273
```

Now, I will find the best k value with highest accuracy.

```python
# find the best k value with highest accuracy
max_accuracy = max(accuracies)
max_accuracy_index = accuracies.index(max_accuracy)

best_k = k_values[max_accuracy_index]
print(f"(K value = {best_k}) got the highest accuracy: {max_accuracy}")
```

```
(K value = 5) got the highest accuracy: 0.7272727272727273
```

---

## 5. Visualization

I created a visualization plot using Matplotlib based on k values and accuracies.

```python
# Visualization
import matplotlib.pyplot as plt
plt.plot(k_values, accuracies, marker='o')
plt.title('Accuracy vs. k Value in KNN')
plt.xlabel('k')
plt.ylabel('Accuracy')
plt.xticks(k_values)  # Set x-axis ticks to k_values
plt.grid(True)
plt.show()
```

![Accuracy vs k](image1.png)

As we can see the above plot, it shows that using 5 nearest neighbors (k=5) in our KNN model gives the most accurate predictions for this diabetes dataset. This means the model performs its best when considering 5 neighbor points to classify a new one. Therefore, k=5 should be used when applying the model to make predictions on new data for this diabetes dataset.
