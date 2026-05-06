# Decision Tree Algorithm

> Written for MSDS (Master of Science in Data Science) Coursework — May 17, 2025
> Implemented entirely from scratch using NumPy, without any ML libraries for the core algorithm.

**Dataset:** Iris (`iris_dataset.csv`) — 150 samples, 4 features, 3 classes

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Dataset Import and Feature Selection](#2-dataset-import-and-feature-selection)
3. [Data Preprocessing](#3-data-preprocessing)
4. [Calculate Entropy](#4-calculate-entropy)
5. [Split Dataset](#5-split-dataset)
6. [Find Best Split (Maximum Information Gain)](#6-find-best-split-maximum-information-gain)
7. [Recursively Build Decision Tree](#7-recursively-build-decision-tree)
8. [Predict for One Sample](#8-predict-for-one-sample)
9. [Predict for Many Samples](#9-predict-for-many-samples)
10. [Model Training and Predicting](#10-model-training-and-predicting)
11. [Visualization](#11-visualization)

---

## 1. Introduction

This document provides a detailed explanation of the implementation of the Decision Tree algorithm using the Iris dataset. The assignment involves implementing the algorithm from scratch, without using any functions or external libraries for the core algorithm.

---

## 2. Dataset Import and Feature Selection

I used the Iris dataset to build a decision tree classifier. The dataset has 150 samples of iris flowers with 4 features each: sepal length, sepal width, petal length, and petal width. There are 3 classes: Iris-setosa, Iris-versicolor, and Iris-virginica.

To keep the model simple, I selected only 2 features: sepal length and sepal width. This also helps to visualize the decision boundary.

```python
import pandas as pd
import numpy as np

df = pd.read_csv('/content/drive/MyDrive/07_Python/iris_dataset.csv')
print(df.head())
print("Shape:", df.shape)
```

```
   Id  SepalLengthCm  SepalWidthCm  PetalLengthCm  PetalWidthCm        Species
0   1            6.9           3.2            5.7           2.3  Iris-virginica
1   2            5.5           2.4            3.8           1.1  Iris-versicolor
...
Shape: (150, 6)
```

```python
from sklearn.preprocessing import LabelEncoder

X = df.iloc[:, [0, 1]].values
y = LabelEncoder().fit_transform(df.iloc[:, -1])

print("Features shape:", X.shape)
print("Classes:", set(y))
```

```
Features shape: (150, 2)
Classes: {0, 1, 2}
```

---

## 3. Data Preprocessing

Firstly, I loaded the dataset from a CSV file and used the first two columns as features (X). The class labels (y) are in the last column, which I converted to numbers using label encoding. I split the data into training (75%) and testing (25%) sets to check the model's performance.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

print("Train size:", X_train.shape)
print("Test size:", X_test.shape)
```

```
Train size: (112, 2)
Test size:  (38, 2)
```

---

## 4. Calculate Entropy

Then, I calculate entropy with the following formula. A small value `1e-9` is added inside `log2` to avoid errors when probability is zero.

$$H(y) = -\sum_{i} p_i \log_2(p_i + \epsilon)$$

```python
from collections import Counter

def entropy(y):
    counts = Counter(y)
    probabilities = np.array([count / len(y) for count in counts.values()])
    return -np.sum(probabilities * np.log2(probabilities + 1e-9))
```

---

## 5. Split Dataset

I split the dataset into two parts: left and right. Samples with feature value less than the threshold go to the left group, others go to the right group. It returns the features and labels for both groups.

```python
def split(X, y, feature_idx, threshold):
    left_mask = X[:, feature_idx] < threshold
    return X[left_mask], y[left_mask], X[~left_mask], y[~left_mask]
```

---

## 6. Find Best Split (Maximum Information Gain)

For finding the best feature and threshold to split dataset for maximum information gain, I built a function called `best_split`.

- This function tries all possible splits to find the best one.
- It checks every feature and every unique value in that feature.
- For each possible split, it calculates the information gain — how much entropy decreases after the split.
- It chooses the split with the highest information gain.
- If a split results in one empty group, it skips it.
- Finally, it returns the best split details (feature, threshold, and data groups) and the gain value.

```python
def best_split(X, y):
    best_gain = -1
    best_split_data = None
    current_entropy = entropy(y)
    n_features = X.shape[1]

    for feature_idx in range(n_features):
        thresholds = np.unique(X[:, feature_idx])
        for t in thresholds:
            X_left, y_left, X_right, y_right = split(X, y, feature_idx, t)
            if len(y_left) == 0 or len(y_right) == 0:
                continue

            left_entropy  = entropy(y_left)
            right_entropy = entropy(y_right)
            weighted_entropy = (len(y_left) / len(y)) * left_entropy + \
                               (len(y_right) / len(y)) * right_entropy
            info_gain = current_entropy - weighted_entropy

            if info_gain > best_gain:
                best_gain = info_gain
                best_split_data = {
                    'feature_idx': feature_idx,
                    'threshold': t,
                    'left': (X_left, y_left),
                    'right': (X_right, y_right)
                }
    return best_split_data, best_gain
```

---

## 7. Recursively Build Decision Tree

Then, I set a function for building decision tree recursively.

- It stops splitting when the depth is too high or all samples belong to one class.
- It uses `best_split` to find the best place to split the data.
- It keeps track of **feature importance** by adding the information gain each time a feature is used to split.
- It builds left and right branches by calling itself again with the new data groups.
- Finally, it returns the tree structure and the feature importance scores.

```python
def build_tree(X, y, depth=0, max_depth=4, feature_importances=None):
    if feature_importances is None:
        feature_importances = {i: 0 for i in range(X.shape[1])}

    if depth >= max_depth or len(set(y)) == 1:
        return Counter(y).most_common(1)[0][0], feature_importances

    split_data, gain = best_split(X, y)
    if gain == -1 or split_data is None:
        return Counter(y).most_common(1)[0][0], feature_importances

    feature_importances[split_data['feature_idx']] += gain

    left_branch,  feature_importances = build_tree(*split_data['left'],  depth + 1, max_depth, feature_importances)
    right_branch, feature_importances = build_tree(*split_data['right'], depth + 1, max_depth, feature_importances)

    return {
        'feature_idx': split_data['feature_idx'],
        'threshold':   split_data['threshold'],
        'left':        left_branch,
        'right':       right_branch
    }, feature_importances
```

---

## 8. Predict for One Sample

Then, the next function used in this model is `predict_single`.

- It starts at the root of the tree.
- If the current node is not a leaf (it is a dictionary), it checks the feature value of x and decides to go left or right.
- It repeats this until it reaches a leaf node, which contains the predicted class.

```python
def predict_single(tree, x):
    while isinstance(tree, dict):
        if x[tree['feature_idx']] < tree['threshold']:
            tree = tree['left']
        else:
            tree = tree['right']
    return tree
```

---

## 9. Predict for Many Samples

Finally, I set a function that predicts classes for many samples. It calls `predict_single` for each sample and collects all predictions into an array.

```python
def predict(tree, X):
    return np.array([predict_single(tree, x) for x in X])
```

---

## 10. Model Training and Predicting

After building all the required functions for Decision Tree, I train the model and predict the results.

```python
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

tree, feature_importances = build_tree(X_train, y_train, max_depth=4)

y_train_pred = predict(tree, X_train)
y_test_pred  = predict(tree, X_test)

print("TRAIN PERFORMANCE")
print("Train Accuracy:", accuracy_score(y_train, y_train_pred))

print("\nTEST PERFORMANCE")
print("Test Accuracy:", accuracy_score(y_test, y_test_pred))

print("\nClassification Report (Test):")
print(classification_report(y_test, y_test_pred, target_names=class_names))

print("Confusion Matrix (Test):")
print(confusion_matrix(y_test, y_test_pred))
```

```
TRAIN PERFORMANCE
Train Accuracy: 0.7857142857142857  (78.57%)

TEST PERFORMANCE
Test Accuracy:  0.7105263157894737  (71.05%)

Classification Report (Test):
                 precision  recall  f1-score  support
Iris-setosa          0.82    0.90      0.86       10
Iris-versicolor      0.57    0.67      0.62       12
Iris-virginica       0.77    0.62      0.69       16
accuracy                             0.71       38

Confusion Matrix (Test):
[[ 9  1  0]
 [ 1  8  3]
 [ 1  5 10]]
```

I trained the decision tree on the training data and tested the model on the test data to see how well it predicts the flower classes. The model achieved a Train Accuracy of 78.57% and a Test Accuracy of 71.05%.

---

## 11. Visualization

I visualized the results in 4 ways:

**1. Decision Boundary** — shows how the tree splits the feature space to separate the classes.

```python
def plot_decision_boundary(X, y, tree, title):
    h = 0.01
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    grid_points = np.c_[xx.ravel(), yy.ravel()]
    Z = predict(tree, grid_points)
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.4, cmap=plt.cm.RdYlBu)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.RdYlBu, edgecolor='k')
    plt.xlabel('Sepal Length')
    plt.ylabel('Sepal Width')
    plt.title(title)
    plt.show()

plot_decision_boundary(X_test, y_test, tree, "Decision Tree Decision Boundaries (Test Set)")
```

![Decision Boundary](image2.png)

**2. Tree Structure** — prints the tree in text form, showing the features and thresholds used at each split.

```python
def print_tree(node, depth=0):
    if isinstance(node, dict):
        print(f"{'|  ' * depth}Feature {node['feature_idx']} < {node['threshold']:.2f}")
        print_tree(node['left'], depth + 1)
        print_tree(node['right'], depth + 1)
    else:
        print(f"{'|  ' * depth}Predict: {node}")

print("\nTree Structure:")
print_tree(tree)
```

![Tree Structure](image3.png)

**3. Feature Importance** — tells us how much each feature contributed to splitting the data. In this case, sepal length was more important than sepal width.

```python
plt.figure(figsize=(6, 4))
plt.bar(range(len(feature_importances)), feature_importances.values(), tick_label=['Sepal Length', 'Sepal Width'])
plt.title("Feature Importance")
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.show()
```

![Feature Importance](image4.png)

**4. Confusion Matrix** — visualizes correct and wrong predictions by the model.

```python
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.show()
```

![Confusion Matrix](image5.png)
