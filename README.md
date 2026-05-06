# ML Algorithms from Scratch

This repository contains my implementations of core Machine Learning algorithms, built entirely from scratch as part of my **MSDS (Master of Science in Data Science)** coursework. No shortcuts — no `sklearn` for the core logic, just NumPy, math, and a lot of manual formula implementation.

Each algorithm folder includes the source code (Jupyter Notebook), dataset, a written explanation (Markdown + PDF), and output figures.

---

## Algorithms

| Algorithm | Dataset | Samples | Key Concept | Result |
|---|---|---|---|---|
| [Linear Regression](linear-regression/) | TV Marketing | 200 | Pearson's R → Slope → Intercept → Predicted Y | r = 0.782 |
| [Logistic Regression](logistic-regression/) | Pima Indians Diabetes | 768 | Sigmoid probability π from β₀ and β₁ | Visualised via Seaborn |
| [Decision Tree](decision-tree/) | Iris | 150 | Entropy, Information Gain, Recursive Tree Building | Train: 78.57% / Test: 71.05% |
| [K-Nearest Neighbors](knn/) | Pima Indians Diabetes | 768 | Euclidean Distance, Majority Voting, Best k Search | Best k=5, Accuracy: 72.73% |
| [Naive Bayes](naive-bayes/) | Iris | 150 | Gaussian PDF, Prior Probability, Posterior Maximisation | Accuracy: 90.00% |

---

## Folder Structure

Each algorithm folder follows the same flat structure:

```
<algorithm>/
├── notebook.ipynb      — source code (Google Colab)
├── dataset.csv         — dataset used
├── explanation.md      — step-by-step re-written explanation with formulas and figures
├── explanation.pdf     — original PDF version of the explanation
└── image*.png          — output figures referenced in explanation.md
```

---

## Tools & Libraries

- **Python** (Google Colab)
- **NumPy** — core algorithm implementation
- **Pandas** — data loading and preprocessing
- **Matplotlib / Seaborn** — visualisation
- **Scikit-learn** — used only for data splitting and evaluation metrics (not for the core algorithm)

---

## About

These assignments were submitted to **Dr. Davood Pour Yousefian Barfeh** as part of the MSDS programme. The goal of each assignment was to understand the algorithm deeply by implementing every step manually — from the formula level — before relying on any library abstraction.

> *"If you can build it from scratch, you truly understand it."*
