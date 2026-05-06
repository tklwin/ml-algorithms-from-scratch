# Naive Bayes Algorithm

> Written for MSDS (Master of Science in Data Science) Coursework — March 22, 2025
> Implemented entirely from scratch using NumPy, without any ML libraries for the core algorithm.

**Dataset:** Iris (`iris_dataset.csv`) — 150 samples, 4 features, 3 classes

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Data Import and Preprocessing](#2-data-import-and-preprocessing)
3. [Train-Test Split](#3-train-test-split)
4. [Class Identification and Prior Calculation](#4-class-identification-and-prior-calculation)
5. [Gaussian Naive Bayes — Mean and Variance](#5-gaussian-naive-bayes--mean-and-variance)
6. [Probability Calculation using Gaussian Formula](#6-probability-calculation-using-gaussian-formula)
7. [Prediction](#7-prediction)
8. [Accuracy Calculation](#8-accuracy-calculation)
9. [Visualization](#9-visualization)
10. [Conclusion](#10-conclusion)

---

## 1. Introduction

This document provides a detailed explanation of the implementation of the Naive Bayes algorithm using the Iris dataset. The assignment involves implementing the algorithm from scratch, without using any functions or external libraries for the core algorithm.

---

## 2. Data Import and Preprocessing

The Iris dataset consists of 150 samples with 5 columns. The features are continuous, and the species is the target label. I removed the unnecessary `Id` column using Pandas. Features were stored in `X` and labels in `y`.

```python
# Import Iris dataset
import pandas as pd
data = pd.read_csv("/content/drive/MyDrive/07_Python/iris_dataset.csv")
data.head()
data.info()
```

```python
# Drop 'Id' column
data = data.drop('Id', axis=1)
```

```python
# Seperate features and classes(labels)
X = data[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']].values
y = data['Species'].values

len(X)
```

---

## 3. Train-Test Split

The dataset was split into an 80-20 ratio using a manual approach, without using external libraries. 80% of the data was used for training, and 20% for testing.

```python
# Split train 80% and test 20%
split_index = int(0.8 * len(X))
print(split_index)
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

print(f"Training Data: {len(X_train)} samples")
print(f"Testing Data: {len(X_test)} samples")
```

```
Training Data: 120 samples
Testing Data: 30 samples
```

---

## 4. Class Identification and Prior Calculation

The three classes in the dataset are Setosa, Versicolor, and Virginica. The prior probability of each class was calculated using the following formula:

$$P(C_k) = \frac{n_k}{N}$$

```python
# Set the variables
unique_classes = []
class_counts = []
total_samples = len(y_train)

# Find unique classes and count number of occurrences
for i in range(total_samples):
  label = y_train[i]
  if label not in unique_classes:
    unique_classes.append(label)
    class_counts.append(1)
  else:
    index = unique_classes.index(label)
    class_counts[index] += 1

print(unique_classes)
print(class_counts)
print(total_samples)
```

```python
# Calculate probability of each class
priors = []
for i in range(len(unique_classes)):
  priors.append(class_counts[i] / total_samples)

# Results
print("Unique Classes:", unique_classes)
print("Class Counts:", class_counts)
print("Class Priors:", priors)

# Validate
print(len(priors))
print(priors[0]+priors[1]+priors[2])
```

```
Unique Classes: ['Iris-virginica', 'Iris-versicolor', 'Iris-setosa']
Class Counts: [41, 38, 41]
Class Priors: [0.3416666666666667, 0.31666666666666665, 0.3416666666666667]
3
1.0
```

Class priors represent the probability of each class before considering the data. The number of samples for each class is divided by the total number of samples to calculate the class priors.

---

## 5. Gaussian Naive Bayes — Mean and Variance

The algorithm assumes that the features follow a Gaussian (Normal) distribution. The mean and variance for each class and feature were calculated using the following formulas:

$$\mu_{k,j} = \frac{1}{n_k}\sum_{i \in C_k} x_{i,j}, \quad \sigma^2_{k,j} = \frac{1}{n_k}\sum_{i \in C_k}(x_{i,j} - \mu_{k,j})^2$$

```python
import numpy as np

# Convert to NumPy arrays for easier calculations
X_train = np.array(X_train)
y_train = np.array(y_train)

# Initialize arrays for storing means and variances
num_features = X_train.shape[1] # numbers of columns in features=4 (e.g., SepalLength, SepalWidth, PetalLength, PetalWidth)
num_classes = len(unique_classes) # number of unique classes=3(e.g., Setosa, Versicolor, Virginica)
means = np.zeros((num_classes, num_features)) # creates empty arrays to store results for mean
variances = np.zeros((num_classes, num_features)) # creates empty arrays to store results for variance.

# Calculate mean and variance for each class
for i in range(num_classes):
    # Select rows where the class matches
    class_data = X_train[y_train == unique_classes[i]] #If unique_classes[i] = 'Setosa', this will filter only Setosa rows from X_train.

    # Calculate mean and variance using NumPy
    means[i] = np.mean(class_data, axis=0)
    variances[i] = np.var(class_data, axis=0)

print("Class Means:\n", means)
print("Class Variances:\n", variances)
```

---

## 6. Probability Calculation using Gaussian Formula

The Gaussian probability density function (PDF) was used to calculate the likelihood of a feature given a class:

$$P(x_j \mid C_k) = \frac{1}{\sqrt{2\pi\sigma^2_{k,j}}} \exp\!\left(-\frac{(x_j - \mu_{k,j})^2}{2\sigma^2_{k,j}}\right)$$

```python
import numpy as np

# Small value to prevent division by zero
epsilon = 1e-9

# Initialize an empty array to store probabilities
num_samples = len(X_test)
probabilities = np.zeros((num_samples, num_classes))

# Calculate class probabilities using Gaussian Naive Bayes
for i in range(num_samples):
    for j in range(num_classes):
        # Start with the prior probability
        class_prob = priors[j]

        for k in range(num_features):
            mean = means[j, k]
            variance = variances[j, k] + epsilon  # Add epsilon to avoid zero variance

            # Calculate Gaussian Probability
            exponent = np.exp(-((X_test[i, k] - mean) ** 2) / (2 * variance))
            gaussian_prob = (1 / np.sqrt(2 * np.pi * variance)) * exponent

            # Multiply probabilities (Naive Bayes assumption)
            class_prob *= gaussian_prob

        probabilities[i, j] = class_prob

print(probabilities)
print(len(probabilities))
```

---

## 7. Prediction

For each sample, the class with the highest posterior probability was selected using the Naive Bayes assumption:

$$\hat{y} = \arg\max_k \; P(C_k) \prod_{j} P(x_j \mid C_k)$$

```python
# Initialize predictions
predictions = np.zeros(num_samples, dtype=object)
print(num_samples)

# Predict class with maximum probability for each sample
for i in range(num_samples):
    # Start with the first class as the best class
    best_class_index = 0
    best_prob = probabilities[i][0]

    # Compare with other class probabilities
    if probabilities[i][1] > best_prob:
        best_class_index = 1
        best_prob = probabilities[i][1]

    if probabilities[i][2] > best_prob:
        best_class_index = 2

    # Store the predicted class
    predictions[i] = unique_classes[best_class_index]

# Output Predictions
print("Predicted Classes:", predictions)
```

This manually finds the class with the highest probability using a simple comparison instead of using `argmax`.

---

## 8. Accuracy Calculation

The accuracy of the model was calculated using the formula:

$$\text{Accuracy} = \frac{\text{Correct Predictions}}{\text{Total Samples}} \times 100$$

```python
# Initialize a counter for correct predictions
correct_predictions = 0

# Compare predicted classes with actual classes
for i in range(num_samples):
    if predictions[i] == y_test[i]:
        correct_predictions += 1

# Calculate accuracy
accuracy = (correct_predictions / num_samples) * 100

# Print results
print("Number of Correct Predictions:", correct_predictions)
print("Total Test Samples:", num_samples)
print(f"Accuracy: {accuracy:.2f}%")
```

```
Number of Correct Predictions: 27
Total Test Samples: 30
Accuracy: 90.00%
```

---

## 9. Visualization

I visualized the results in 3 ways using Seaborn, Matplotlib, and Sklearn's confusion matrix.

**Class Distribution** — the dataset has 3 classes with 50 samples each. It is balanced, making it suitable for Naive Bayes.

```python
import seaborn as sns
import matplotlib.pyplot as plt

# Plot class distribution
sns.countplot(x='Species', data=data)
plt.title('Class Distribution in Iris Dataset')
plt.xlabel('Species')
plt.ylabel('Count')
plt.show()
```

![Class Distribution](image6.png)

**Confusion Matrix**

```python
from sklearn.metrics import confusion_matrix
import seaborn as sns

# Generate confusion matrix
conf_matrix = confusion_matrix(y_test, predictions)

# Plot the matrix
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=unique_classes, yticklabels=unique_classes)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()
```

![Confusion Matrix](image7.png)

- 9 Iris-virginica samples were correctly classified, with no misclassifications.
- 12 Iris-versicolor samples were correctly classified, with no misclassifications.
- 6 Iris-setosa samples were correctly classified, but 3 were misclassified as Iris-versicolor.

**Accuracy Bar Chart**

```python
# Assuming you've calculated accuracy using the previous step
labels = ['Correct Predictions', 'Incorrect Predictions']
values = [correct_predictions, num_samples - correct_predictions]

plt.figure(figsize=(6, 4))
plt.bar(labels, values, color=['green', 'red'])
plt.title(f'Model Accuracy: {accuracy:.2f}%')
plt.ylabel('Number of Samples')
plt.show()
```

![Accuracy Bar Chart](image8.png)

- The model achieved 90% accuracy.
- Out of the total test samples, 27 were correctly predicted (green bar).
- 3 samples were misclassified (red bar).

---

## 10. Conclusion

The Naive Bayes classifier was implemented successfully, achieving a reasonable accuracy on the Iris dataset. The results show the effectiveness of the Naive Bayes algorithm for classification tasks with Gaussian assumptions.
