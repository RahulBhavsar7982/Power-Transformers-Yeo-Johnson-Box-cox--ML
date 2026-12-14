# Power Transformers (Box-Cox & Yeo-Johnson) on Concrete Strength Data

A hands-on Jupyter notebook that shows how **Power Transformers** make skewed features more normal, and how much that improves a **Linear Regression** model, using scikit-learn's `PowerTransformer` with the Box-Cox and Yeo-Johnson methods.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)

---

## Overview

Linear models work best when features are roughly bell-shaped (normally distributed). Real data is often skewed, and a **Power Transformer** finds the best power transformation for each column automatically (the *lambda* value) to make its distribution closer to normal.

This project predicts the **compressive strength of concrete** from its ingredients and compares three setups: no transformation, Box-Cox, and Yeo-Johnson.

## Dataset

The **Concrete Compressive Strength** dataset: 1,030 samples, 8 input features, no missing values.

| Column | Description |
| ------ | ----------- |
| `Cement` | Amount of cement in the mix |
| `Blast Furnace Slag` | Amount of blast furnace slag |
| `Fly Ash` | Amount of fly ash |
| `Water` | Amount of water |
| `Superplasticizer` | Amount of superplasticizer |
| `Coarse Aggregate` | Amount of coarse aggregate |
| `Fine Aggregate` | Amount of fine aggregate |
| `Age` | Age of the concrete in days |
| `Strength` | **Target:** compressive strength |

## What the Notebook Covers

1. **Data loading and checks:** `head()`, `describe()` and a missing-value check.
2. **Train/test split:** 80/20 with `random_state=42`.
3. **Baseline:** Linear Regression on the raw data, scored with R² on the test set and 5-fold cross-validation.
4. **Checking distributions:** histogram with KDE and a QQ plot for every feature.
5. **Box-Cox transformation:** fitted on the training set, applied to both sets, with the learned lambda for each column.
6. **Yeo-Johnson transformation:** the same experiment with scikit-learn's default method.
7. **Before vs. after plots** for every feature, to see the distributions become more bell-shaped.

## Results

| Approach | Test R² | 5-fold CV R² |
| -------- | ------- | ------------ |
| Linear Regression (no transform) | 0.628 | 0.461 |
| Box-Cox | 0.804 | 0.666 |
| **Yeo-Johnson** | **0.816** | **0.683** |

Power transformations lift the cross-validated R² of the same simple model from about **0.46 to 0.68**, without changing the model at all.

## Key Takeaways

- **Better data beats a fancier model:** the same Linear Regression improves a lot just by fixing the feature distributions.
- **Box-Cox** only works on **strictly positive** data. This dataset has many zeros (`Blast Furnace Slag`, `Fly Ash`, `Superplasticizer`), so a tiny value (`1e-7`) had to be added to every value as a workaround.
- **Yeo-Johnson** handles zero and negative values directly, so no workaround is needed. It is also the default in scikit-learn and gave the best score here.
- The **lambda** value shows what transformation was applied: close to 0 behaves like a log transform, 1 means almost no change, and values above 1 stretch the data.
- Always **fit the transformer on the training set only**, then use `transform` on the test set.

## Tech Stack

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- SciPy
- scikit-learn

## Project Structure

```
.
├── PowerTransform.ipynb    # Main notebook
├── concrete_data.csv       # Dataset
└── README.md
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/RahulBhavsar7982/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install the dependencies**
   ```bash
   pip install numpy pandas matplotlib seaborn scipy scikit-learn jupyter
   ```

3. **Launch the notebook**
   ```bash
   jupyter notebook PowerTransform.ipynb
   ```

> **Note:** Make sure `concrete_data.csv` is in the same folder as the notebook.

## Example

```python
from sklearn.preprocessing import PowerTransformer
from sklearn.linear_model import LinearRegression

pt = PowerTransformer(method='yeo-johnson')   # default method
X_train_t = pt.fit_transform(X_train)
X_test_t = pt.transform(X_test)

model = LinearRegression().fit(X_train_t, y_train)
print(model.score(X_test_t, y_test))
```

## Author

**Rahul Bhavsar**
B.Sc. Computer Science student | Aspiring Data Scientist
GitHub: [@RahulBhavsar7982](https://github.com/RahulBhavsar7982)

## Next Steps

- Put the transformer and model in a single `Pipeline` for cleaner cross-validation
- Compare with other models (Ridge, Random Forest, Gradient Boosting)
- Compare Power Transformers with Log and Quantile transformers

---

If you found this useful, consider giving the repo a star.
