# Customer Churn Prediction

**Project Year:** 2024  
**GitHub Publication:** 2026  

> This project was originally developed in 2024 and was later organised, documented, and published on GitHub in 2026.

## Project Overview

Customer churn prediction helps organisations identify customers who are likely to discontinue a product or service. Early identification allows businesses to design retention campaigns, improve customer experience, and prioritise high-risk customers.

This project analyses bank customer information and develops machine learning models to predict whether a customer will churn. It includes exploratory data analysis, preprocessing, feature selection, logistic regression, hyperparameter tuning, and class-imbalance handling with SMOTE and SMOTENC.

## Business Problem

The objective is to classify customers into two groups:

- `0` — customer did not churn
- `1` — customer churned

A useful churn model should not only achieve good overall accuracy but should also identify a meaningful proportion of customers who actually churn. For that reason, recall and F1-score for the churn class are important evaluation measures.

## Repository Structure

```text
Customer-Churn-Prediction/
│
├── Customer_Churn_Prediction.ipynb
├── Customer_Churn_Prediction_SMOTE.ipynb
├── README.md
├── requirements.txt
├── DATASET.md
└── .gitignore
```

## Dataset

The notebooks expect the dataset at:

```text
Dataset/Bank Customer Churn Prediction.csv
```

The dataset file itself is not included in this package because it was not provided with the uploaded notebooks.

Features used in the project include:

- `customer_id`
- `credit_score`
- `country`
- `gender`
- `age`
- `tenure`
- `balance`
- `products_number`
- `credit_card`
- `active_member`
- `estimated_salary`
- `churn`

Before running the notebooks, create a folder named `Dataset` and place the CSV file inside it using the exact filename:

```text
Bank Customer Churn Prediction.csv
```

## Project Workflow

### 1. Exploratory Data Analysis

The notebooks examine:

- Dataset structure and column values
- Class distribution of churned and non-churned customers
- Distributions of continuous variables
- Outliers using box plots
- Churn imbalance

Visualisation is performed using Matplotlib and Seaborn.

### 2. Data Cleaning

The following preprocessing steps are included:

- Removal of the customer identifier
- Outlier treatment using the interquartile range method
- Separation of continuous and categorical features
- One-hot encoding and label encoding
- Min-max feature scaling

### 3. Baseline Classification Model

The primary model is Logistic Regression.

The baseline notebook includes:

- Train-test splitting
- Stratified sampling
- Logistic Regression training
- Accuracy evaluation
- Confusion matrix
- Precision, recall, and F1-score
- Grid Search cross-validation

### 4. Feature Analysis and Selection

The project explores multiple feature-selection methods:

- Chi-square testing for categorical relationships
- ANOVA-based analysis
- Forward sequential feature selection
- Backward sequential feature elimination
- Logistic Regression regularisation

### 5. Class-Imbalance Handling

The second notebook investigates:

- `SMOTE` for continuous features
- `SMOTENC` for mixed continuous and categorical features
- Balanced class distributions
- Logistic Regression after oversampling
- Comparison of churn recall and F1-score

SMOTENC is more suitable than basic SMOTE when categorical variables are present because it treats categorical and numerical features differently during synthetic sample generation.

## Models and Techniques

- Logistic Regression
- Grid Search CV
- Sequential Feature Selection
- Chi-square testing
- ANOVA
- SMOTE
- SMOTENC
- One-hot encoding
- Label encoding
- MinMaxScaler

## Evaluation Metrics

The notebooks evaluate model performance using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Classification report
- Cross-validation score

For churn prediction, recall for class `1` is especially important because it measures how many actual churned customers were detected.

## Results Observed in the Notebooks

The original Logistic Regression workflow achieved approximately:

```text
Training accuracy: 82.67%
Testing accuracy: 82.04%
```

However, the churn class had substantially lower recall than the non-churn class.

The SMOTENC workflow produced a more balanced classification result, with approximately:

```text
Testing accuracy: 74.53%
Churn precision: 73%
Churn recall: 76%
Churn F1-score: 75%
```

These values reflect the outputs stored in the uploaded notebooks. The SMOTE notebook currently performs oversampling and scaling before the train-test split, so these figures should be treated as experimental rather than final validated performance.

## Important Technical Limitation

The current SMOTE and SMOTENC notebook applies oversampling before splitting the data into training and testing sets. This can cause data leakage because synthetic information may influence both sets.

The recommended sequence is:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train,
    y_train
)

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train_resampled)
X_test_scaled = scaler.transform(X_test)
```

Only the training data should be oversampled. The test set should remain untouched so that it represents real-world customer distribution.

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/Data_Science.git
cd Data_Science/Customer-Churn-Prediction
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on macOS or Linux:

```bash
source venv/bin/activate
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

## Running the Project

1. Create a folder named `Dataset`.
2. Add `Bank Customer Churn Prediction.csv` to that folder.
3. Open either notebook.
4. Run the cells in order.

Start with:

```text
Customer_Churn_Prediction.ipynb
```

Then review the imbalance-handling experiments in:

```text
Customer_Churn_Prediction_SMOTE.ipynb
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- MLxtend
- SciPy
- Jupyter Notebook

## Skills Demonstrated

- Binary classification
- Customer churn analytics
- Exploratory data analysis
- Data preprocessing
- Feature engineering
- Statistical feature analysis
- Feature selection
- Hyperparameter tuning
- Imbalanced classification
- Model evaluation
- Business-oriented interpretation of metrics

## Future Improvements

- Apply SMOTE or SMOTENC only to the training set
- Build a Scikit-learn or Imbalanced-learn pipeline
- Compare Logistic Regression with Random Forest, XGBoost, and LightGBM
- Perform threshold tuning based on business costs
- Add ROC-AUC and Precision-Recall curves
- Use cross-validation designed for imbalanced datasets
- Add model explainability
- Save the trained preprocessing pipeline and model
- Build a Streamlit prediction application
- Add customer retention recommendations based on churn drivers

## Author

**Saketh Rao**

Data Science and Machine Learning portfolio project.

## Disclaimer

This project was created for educational and portfolio purposes. Model results depend on the dataset, preprocessing decisions, class-balancing method, and evaluation design.
