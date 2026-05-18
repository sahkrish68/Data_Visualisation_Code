# 📊 CSC-40048 — Bank Marketing Data Visualisation & Classification

> A data science project analysing the **UCI Bank Marketing Dataset** to predict whether a client will subscribe to a term deposit, using exploratory data analysis and multiple machine learning classifiers.

---

## 📑 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Methodology](#methodology)
  - [1. Data Loading & Exploration](#1-data-loading--exploration)
  - [2. Exploratory Data Analysis (EDA)](#2-exploratory-data-analysis-eda)
  - [3. Data Preprocessing](#3-data-preprocessing)
  - [4. Model Training & Evaluation](#4-model-training--evaluation)
- [Results & Visualisations](#results--visualisations)
- [Author](#author)

---

## Overview

This project is submitted as part of the **CSC40070** module. It applies data visualisation techniques and supervised machine learning to the UCI Bank Marketing dataset to:

1. Understand the distribution and relationships in the data through rich visualisations.
2. Predict customer subscription to a **term deposit** (`yes` / `no`) using classification algorithms.
3. Evaluate and compare the performance of multiple classifiers.

---

## Dataset

**Source:** [UCI Machine Learning Repository — Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)

| Property         | Value                                |
|-----------------|--------------------------------------|
| Records          | 45,211                               |
| Features         | 17 (16 input + 1 target)             |
| Target Variable  | `y` — Has the client subscribed to a term deposit? |
| Class Imbalance  | ~88.3% `no`, ~11.7% `yes`           |

### Feature Summary

| Feature      | Type        | Description                                         |
|-------------|-------------|-----------------------------------------------------|
| `age`        | Numerical   | Age of the client                                   |
| `job`        | Categorical | Type of job                                         |
| `marital`    | Categorical | Marital status                                      |
| `education`  | Categorical | Education level                                     |
| `default`    | Categorical | Has credit in default?                              |
| `balance`    | Numerical   | Average yearly balance (euros)                      |
| `housing`    | Categorical | Has a housing loan?                                 |
| `loan`       | Categorical | Has a personal loan?                                |
| `contact`    | Categorical | Contact communication type                          |
| `day`        | Numerical   | Last contact day of month                           |
| `month`      | Categorical | Last contact month of year                          |
| `duration`   | Numerical   | Last contact duration (seconds)                     |
| `campaign`   | Numerical   | Number of contacts during this campaign             |
| `pdays`      | Numerical   | Days since last contact (-1 = not previously contacted) |
| `previous`   | Numerical   | Number of contacts before this campaign             |
| `poutcome`   | Categorical | Outcome of the previous marketing campaign          |
| `y`          | Target      | Subscribed to term deposit? (`yes` / `no`)          |

---

## Project Structure

```
Data_Visualisation_Code/
│
├── CSC40070.ipynb          # Main Jupyter Notebook (analysis + models)
├── README.md               # Project documentation (this file)
│
└── figures/                # Auto-generated visualisation outputs (PNG, 300 DPI)
    ├── target_distribution.png
    ├── age_distribution_by_subscription.png
    └── ...
```

> **Note:** The `figures/` directory and the `bank_marketing/` data directory are created automatically when the notebook is executed. They are not committed to version control.

---

## Technologies Used

| Library / Tool       | Version | Purpose                                    |
|---------------------|---------|--------------------------------------------|
| Python               | ≥ 3.8   | Core programming language                  |
| Jupyter Notebook     | —       | Interactive development environment        |
| pandas               | —       | Data manipulation and analysis             |
| NumPy                | —       | Numerical computations                     |
| Matplotlib           | —       | Base plotting library                      |
| Seaborn              | —       | Statistical data visualisation             |
| scikit-learn         | —       | Machine learning (preprocessing + models)  |
| requests / zipfile   | —       | Dataset download and extraction            |

---

## Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip or conda package manager
- Internet connection (for dataset download)

### Steps

1. **Clone the repository:**

   ```bash
   git clone https://github.com/sahkrish68/Data_Visualisation_Code.git
   cd Data_Visualisation_Code
   ```

2. **Create and activate a virtual environment (recommended):**

   ```bash
   python -m venv venv
   source venv/bin/activate        # macOS / Linux
   venv\Scripts\activate           # Windows
   ```

3. **Install required dependencies:**

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn requests jupyter
   ```

4. **Launch the notebook:**

   ```bash
   jupyter notebook CSC40070.ipynb
   ```

---

## Usage

Simply open and run all cells in `CSC40070.ipynb` sequentially. The notebook will:

- **Automatically download** the UCI Bank Marketing dataset from the UCI repository.
- **Extract** and load the data into a pandas DataFrame.
- **Generate** all visualisations (saved to the `figures/` directory at 300 DPI).
- **Train and evaluate** three classifiers and print performance metrics.

> ⚠️ An active internet connection is required on first run to download the dataset.

---

## Methodology

### 1. Data Loading & Exploration

- Downloads `bank+marketing.zip` directly from the UCI repository.
- Loads `bank-full.csv` (semicolon-delimited) into a pandas DataFrame.
- Checks dataset shape, column names, missing values, and class distribution.

**Key finding:** The dataset is **highly imbalanced** — approximately 88.3% of clients did *not* subscribe to a term deposit.

### 2. Exploratory Data Analysis (EDA)

A series of visualisations are produced to understand the data:

| Visualisation                          | Insight                                                   |
|----------------------------------------|-----------------------------------------------------------|
| Target Distribution (count + %)        | Highlights severe class imbalance                         |
| Age Distribution by Subscription       | Older and younger clients more likely to subscribe        |
| Job Type vs. Subscription              | Students and retirees show higher subscription rates      |
| Balance Distribution                   | Subscribers tend to have higher account balances          |
| Contact Duration vs. Subscription      | Longer call duration strongly correlates with subscription |
| Correlation Heatmap                    | Identifies numeric feature relationships                  |
| Previous Outcome Analysis              | Prior campaign success is a strong predictor              |

All figures are saved to `figures/` at 300 DPI.

### 3. Data Preprocessing

A scikit-learn **Pipeline** with a **ColumnTransformer** is used for clean, reproducible preprocessing:

- **Numerical features** → `StandardScaler` (zero mean, unit variance)
- **Categorical features** → `OneHotEncoder` (handles unknown categories)
- **Train/Test Split** → 80% training / 20% testing (stratified)

### 4. Model Training & Evaluation

Three classifiers are trained and compared:

| Model                   | Key Characteristics                          |
|------------------------|----------------------------------------------|
| Logistic Regression     | Linear baseline model                        |
| Decision Tree Classifier| Non-linear, interpretable tree structure     |
| Random Forest Classifier| Ensemble of trees, typically highest accuracy|

**Evaluation metrics used:**

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Confusion Matrix
- Classification Report

---

## Results & Visualisations

All generated plots are stored in the `figures/` directory. Example outputs include:

**Target Distribution**
Shows the class imbalance — 39,922 clients said *No* vs. 5,289 clients said *Yes* to a term deposit subscription.

**Age Distribution by Subscription Status**
Reveals that clients under 30 and over 60 are disproportionately more likely to subscribe.

> For full quantitative results (accuracy, F1, AUC), please run the notebook and refer to the printed outputs in the final cells.

---

## Author

**Krish Bikram Sah**
*MSc Advanced Computing*
Module: **CSC-40048 — Data Visualisation**

---

## License

This project is submitted for academic assessment. Code is provided for educational reference only.
