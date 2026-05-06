# Logistic Regression Algorithm

> Written for MSDS (Master of Science in Data Science) Coursework — May 3, 2025
> Implemented entirely from scratch using NumPy, without any ML libraries for the core algorithm.

**Dataset:** Pima Indians Diabetes Database (`pima_diabetes.csv`) — 768 samples, 9 columns

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Data Import and Find Correlation](#2-data-import-and-find-correlation)
3. [Filter only 100 rows and 2 columns](#3-filter-only-100-rows-and-2-columns)
4. [Find Summation of Independent and Dependent Variables](#4-find-summation-of-independent-and-dependent-variables)
5. [Find independent variable coefficient β₁](#5-find-independent-variable-coefficient-β₁)
6. [Find the intercept value of the dependent variable β₀](#6-find-the-intercept-value-of-the-dependent-variable-β₀)
7. [Find probability π](#7-find-probability-π)
8. [Plot the Regression Line using Seaborn and Matplotlib](#8-plot-the-regression-line-using-seaborn-and-matplotlib)

---

## 1. Introduction

This document provides a detailed explanation of the implementation of Logistic Regression algorithm using the Pima Indians Diabetes Database. The assignment involves implementing the algorithm from scratch, without using any functions or external libraries for the core algorithm.

---

## 2. Data Import and Find Correlation

This dataset is from [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database). It is originally from the National Institute of Diabetes and Digestive and Kidney Diseases. The objective is to diagnostically predict whether or not a patient has diabetes. All patients are females at least 21 years old of Pima Indian heritage. Dataset consists of 768 samples with 9 columns.

I find the most important feature that affects the outcome result using a correlation matrix and heatmap.

```python
# Load dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

df = pd.read_csv('/content/drive/MyDrive/Colab Notebooks/pima_diabetes.csv')

# Calculate the correlation matrix
correlation_matrix = df.corr()

# Visualize the correlation matrix using a heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of Pima Diabetes Dataset')
plt.show()
```

![Correlation Heatmap](image1.png)

---

## 3. Filter only 100 rows and 2 columns

For this assignment, I filtered only 100 rows and select the most relevant feature (Glucose) for Diabetes Outcome based on Correlation value (0.47).

```python
# Filter only 100 rows and select Glucose feature
x = df['Glucose'].values[:100]
y = df['Outcome'].values[:100]

print("x (Glucose):\n", x)
print("\ny (Outcome):\n", y)
```

---

## 4. Find Summation of Independent and Dependent Variables

Then, I calculated summation of Independent Variable — Sum_x and Dependent Variable — Sum_y.

```python
sum_x = np.sum(x)
print(f"Summation of Independent Variables: {sum_x}")
sum_y = np.sum(y)
print(f"Summation of Dependent Variables: {sum_y}")
```

```
Summation of Independent Variables: 11794
Summation of Dependent Variables: 37
```

---

## 5. Find independent variable coefficient β₁

Then, I find the independent variable coefficient using this formula.

$$\beta_1 = \sqrt{\frac{\sum(x - \bar{x})^2}{n-1}}$$

```python
x_mean = np.mean(x)

B1 = np.sqrt(np.sum((x - x_mean)**2)/(len(x)-1))
print(f"B1_The independent variable coefficient: {B1}")
```

```
B1_The independent variable coefficient: 33.712635883030835
```

---

## 6. Find the intercept value of the dependent variable β₀

Then, I find the constant value that moves the curve left and right, intercept value of the dependent variable when independent variable is zero (0) using this formula.

$$\beta_0 = \frac{\sum y - \beta_1 \sum x}{n}$$

```python
B0 = (sum_y - B1*sum_x)/len(x)
print(f"B0_The constant value that moves the curve left and right, intercept value of the dependent variable when independent variable is zero (0): {B0}")
```

```
B0_The constant value that moves the curve left and right, intercept value of the dependent variable when independent variable is zero (0): -3975.6982760446567
```

---

## 7. Find probability π

Then, I find the probability π using this formula.

$$\pi = \frac{e^{\beta_0 + \beta_1 x}}{1 + e^{\beta_0 + \beta_1 x}}$$

```python
e = 2.718
pi = (e**(B0 + B1*x))/(1 + e**(B0 + B1*x))
print(pi)
```

---

## 8. Plot the Regression Line using Seaborn and Matplotlib

Finally, I visualize the result using Matplotlib for Scatterplot and Regression Line.

```python
# Plot logistic regression with seaborn using x, y, pi

# Create a DataFrame for seaborn
df = pd.DataFrame({'x': x, 'y': y})

# Plot the logistic regression using seaborn
sns.regplot(x='x', y='y', data=df, logistic=True, ci=None)
plt.title("Glucose Vs Diabetes Outcome \n Logistic Regression")
plt.xlabel("Glucose")
plt.ylabel("Diabetes Outcome")
plt.show()
```

![Logistic Regression Plot](image5.png)
