# 🏡 Real-State-USA — End-to-End Machine Learning & Valuation Pipeline

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-1192EE.svg)](https://xgboost.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/ML-CatBoost-FFCC00.svg)](https://catboost.ai/)
[![TensorFlow](https://img.shields.io/badge/Deep%20Learning-TensorFlow%2FKeras-FF6F00.svg)](https://www.tensorflow.org/)
[![Dataset](https://img.shields.io/badge/Kaggle-USA%20Real%20Estate-20BEFF.svg)](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset)

A comprehensive Data Science and Machine Learning project that predicts housing prices across the United States using advanced data imputation, feature engineering, outlier mitigation, and a comparison of state-of-the-art regression algorithms and Deep Neural Networks.

---

## 📊 Dataset Information

Due to GitHub file size limitations (>100MB), raw dataset files are excluded from this repository. 
You can download the full dataset directly from Kaggle:
👉 **[USA Real Estate Dataset on Kaggle](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset)**

Place the downloaded CSV files inside the `data_set/` folder prior to running the notebooks.

---

## ⚙️ Data Science & ML Pipeline Workflow

The repository is modularly structured into three core phases:

```text
Real-State-USA/
├── EDA/
│   └── EDA.ipynb              # Exploratory Data Analysis & Statistical Visualizations
├── preprocessing/
│   ├── processing.ipynb       # Data cleaning, Outlier handling & Log transformations
│   └── update_process.ipynb  # Iterative Imputation (MICE) & Feature Engineering
├── Modeling/
│   └── model.ipynb           # Model Training, Hyperparameter Tuning & Neural Networks
├── .gitignore
└── README.md
```

---

## 🔬 Methodology & Key Techniques

### 1. Exploratory Data Analysis (EDA)
- Analyzed price distributions across US states and cities.
- Investigated non-linear relationships between bedroom count, bathroom count, lot acreage, and final house price.
- Generated correlation matrices to identify multicollinearity.

### 2. Preprocessing & Feature Engineering
- **Advanced Data Imputation**: Utilized `IterativeImputer` (Multivariate Imputation by Chained Equations - MICE) and Random Forest Imputers for missing `bed`, `bath`, `house_size`, and `acre_lot` fields.
- **Skewness & Outlier Reduction**: Applied logarithmic transformation (`np.log1p`) to skewed numerical distributions and capped extreme price outliers using IQR bounds.
- **Feature Construction**: Formulated composite domain features such as `bed_to_bath_ratio` to capture functional home layout ratios.

### 3. Model Benchmark & Optimization
Evaluated multiple machine learning regression architectures with cross-validation and hyperparameter optimization via `GridSearchCV` & `RandomizedSearchCV`:

| Model | Technique / Library | Optimization Method | Primary Metrics |
| :--- | :--- | :--- | :--- |
| **Random Forest** | `RandomForestRegressor` | Grid Search & Out-of-bag scoring | $R^2$ Score, MAE, MSE |
| **XGBoost** | `XGBRegressor` | Randomized Search CV | $R^2$ Score, MAE, MSE |
| **CatBoost** | `CatBoostRegressor` | Fine-tuned depth & learning rate | $R^2$ Score, MAE, MSE |
| **Deep Learning** | `Keras Sequential` (TensorFlow) | Adam Optimizer (100 Epochs) | Test MAE, Test MSE |

---

## 🚀 How to Run locally

### Prerequisites
Install the required Python packages:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost catboost tensorflow
```

### Execution Order
1. Download the dataset into `data_set/`.
2. Run `preprocessing/processing.ipynb` & `preprocessing/update_process.ipynb` to clean and engineer features.
3. Run `EDA/EDA.ipynb` to inspect data insights.
4. Run `Modeling/model.ipynb` to train models and evaluate metrics.

---

## 📜 License

This project is licensed under the MIT License. See `LICENSE` for details.
