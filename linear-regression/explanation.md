# Linear Regression Algorithm

> Written for MSDS (Master of Science in Data Science) Coursework — April 18, 2025
> Implemented entirely from scratch using NumPy, without any ML libraries for the core algorithm.

**Dataset:** TV Marketing (`tvmarketing.csv`) — 200 samples, 2 columns (TV ad budget → Sales)

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Data Import and Add to Numpy Array](#2-data-import-and-add-to-numpy-array)
3. [Find Pearson's Correlation Coefficient (R)](#3-find-pearsons-correlation-coefficient-r)
4. [Find Standard Deviation of x and y](#4-find-standard-deviation-of-x-and-y)
5. [Find value of Slope (b)](#5-find-value-of-slope-b)
6. [Find value of Intercept (a)](#6-find-value-of-intercept-a)
7. [Find predicted Y values](#7-find-predicted-y-values)
8. [Find Standard Error (e)](#8-find-standard-error-e)
9. [Plot the Regression Line](#9-plot-the-regression-line)

---

## 1. Introduction

This document provides a detailed explanation of the implementation of Linear Regression algorithm using the tvmarketing dataset. The assignment involves implementing the algorithm from scratch, without using any functions or external libraries for the core algorithm.

---

## 2. Data Import and Add to Numpy Array

This dataset is from Kaggle. It contains data on the budget allocated for TV advertisements with the resulting sales. Dataset consists of 200 samples with 2 columns.

- TV — Budget of advertisements in TV = x-axis
- Sales = y-axis

```python
import numpy as np

# Load CSV data
data = np.genfromtxt('/content/drive/MyDrive/Colab Notebooks/tvmarketing.csv', delimiter=',', skip_header=1)

# Separate columns
x = data[:, 0]
y = data[:, 1]
```

---

## 3. Find Pearson's Correlation Coefficient (R)

Firstly, I find R values using this formula.

$$r = \frac{n\sum xy - \sum x \sum y}{\sqrt{\left(n\sum x^2 - \left(\sum x\right)^2\right)\left(n\sum y^2 - \left(\sum y\right)^2\right)}}$$

```python
# Compute all necessary sums
n = len(x)
sum_x = np.sum(x)
sum_y = np.sum(y)
sum_xy = np.sum(x * y)
sum_x2 = np.sum(x**2)
sum_y2 = np.sum(y**2)

# Apply the formula
numerator = (n * sum_xy) - (sum_x * sum_y)
denominator = np.sqrt((n * sum_x2 - sum_x**2) * (n * sum_y2 - sum_y**2))

r = numerator / denominator

print(f"Pearson correlation coefficient (raw score formula): {r}")
```

```
Pearson correlation coefficient (raw score formula): 0.7822244248616065
```

---

## 4. Find Standard Deviation of x and y

Then, I find Standard Deviation of x and y values using this formula.

$$SD_x = \sqrt{\frac{\sum(x - \bar{x})^2}{n-1}}, \quad SD_y = \sqrt{\frac{\sum(y - \bar{y})^2}{n-1}}$$

```python
x_mean = np.mean(x)
y_mean = np.mean(y)

SDx = np.sqrt(np.sum((x - x_mean)**2)/(len(x)-1))
print(f"Standard Deviation of Independent Variable_SDx: {SDx}")

SDy = np.sqrt(np.sum((y - y_mean)**2)/(len(y)-1))
print(f"Standard Deviation of Dependent Variable_SDy: {SDy}")
```

```
Standard Deviation of Independent Variable_SDx: 85.85423631490808
Standard Deviation of Dependent Variable_SDy: 5.217456565710478
```

---

## 5. Find value of Slope (b)

Then, I find the value of Slope (b) using this formula.

$$b = r \cdot \frac{SD_y}{SD_x}$$

```python
b = r * (SDy/SDx)
print(f"Slope b: {b}")
```

```
Slope b: 0.047536640433019736
```

---

## 6. Find value of Intercept (a)

Then, I find the value of Intercept (a) using this formula.

$$a = \bar{y} - b\bar{x}$$

```python
a = y_mean - (b*x_mean)
print(f"Intercept a: {a}")
```

```
Intercept a: 7.0325935491276965
```

---

## 7. Find predicted Y values

Then, I find the predicted Y values using this formula.

$$\hat{Y} = a + bx$$

```python
Y = a + (b*x)
print (f"Predicted Y values: {Y}")
```

---

## 8. Find Standard Error (e)

Then, I find the Standard Error (e) using this formula. To get positive number, I used squared method.

$$e^2 = (y - \hat{Y})^2$$

```python
e = y - Y
e2 = e**2
print (f"Residuals or Errors (Square method to get positives): {e2} ")
```

---

## 9. Plot the Regression Line

Finally, I visualize the result using Matplotlib for Scatterplot and Regression Line.

```python
# Scatter plot and Linear Regression Line
import matplotlib.pyplot as plt
plt.scatter(x, y, color='blue', label='Acutual data')
plt.scatter(x, Y, color='violet', label="Predicted data")
plt.plot(x, Y, color='red', label="Regression Line")
plt.xlabel('x = TV')
plt.ylabel('y = Sales')
plt.legend()
plt.title('Linear Regression Line')
plt.show
```

![Regression Line](image7.png)
