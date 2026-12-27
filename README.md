# Stock Market Volatility Prediction Using Machine Learning

## About the Project

Stock market volatility refers to the degree of variation in stock prices over a period of time. Understanding volatility helps in analysing market behaviour and identifying periods of uncertainty.

This project explores the use of machine learning techniques to identify periods of relatively high stock market volatility using historical NIFTY 50 data and economic and geopolitical indicators.

The project was developed as part of the **Foundations of Machine Learning (FML)** course.

## Objectives

- Analyse historical NIFTY 50 returns and volatility.
- Study the relationship between economic indicators and stock market behaviour.
- Apply machine learning algorithms to classify high- and low-volatility periods.
- Compare the performance of different classification models.
- Examine the importance of different input features.

## Dataset

The dataset used in this project was obtained from Mendeley Data:

[Climate Policy Uncertainty and Indian Sectoral Indices](https://data.mendeley.com/datasets/fm3jtpss4d/1)

The downloaded Excel file contains two sheets:

**1. Dependent Variables**
- Daily values of different NIFTY sectoral indices.

**2. Independent Variables**
- CPU Index
- MCCC Index
- NIFTY 50
- GPR Index
- Oil Price
- Gold Price
- India VIX

For the machine learning analysis, monthly NIFTY 50 observations and the corresponding economic and geopolitical indicators from the Independent sheet were used.

The dataset covers December 2006 to June 2024.

## Methodology

### 1. Data Understanding and Preprocessing

- Loaded and inspected the dataset.
- Checked for missing values and duplicate dates.
- Converted date columns and numerical values into appropriate formats.
- Calculated monthly NIFTY 50 log returns.

### 2. Exploratory Data Analysis

Exploratory analysis was performed to understand the behaviour of stock market returns and economic indicators.

The analysis includes:

- Monthly NIFTY 50 returns.
- Rolling three-month volatility.
- Trends in economic and geopolitical indicators.
- Correlation analysis between the variables.

### 3. Feature Preparation

The standard deviation of NIFTY 50 returns over the next three months was used to represent future volatility.

The target variable was divided into two categories using the median volatility calculated from the training data:

- **High Volatility:** Future volatility above the median threshold.
- **Low Volatility:** Future volatility at or below the median threshold.

Previous month's indicator values and NIFTY 50 returns were used as input features.

### 4. Machine Learning Models

Three classification algorithms were implemented:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

A chronological training and testing split was used to maintain the time order of observations. A three-observation gap was also maintained between the training and testing sets to reduce overlap between future-volatility target windows.

### 5. Model Evaluation

The models were evaluated using:

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Results and Discussion

The performance of the three models is summarised below:

| Model | Accuracy | Balanced Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 71.43% | 48.39% | 0% | 0% | 0% |
| Decision Tree | 71.43% | 60.12% | 44.44% | 36.36% | 40% |
| Random Forest | 64.29% | 46.48% | 16.67% | 9.09% | 11.76% |

Among the three models, the Decision Tree performed relatively better, achieving the highest balanced accuracy, precision, recall and F1 score.

Logistic Regression achieved 71.43% accuracy but failed to identify high-volatility observations in the test set. Random Forest also showed limited performance in identifying high-volatility periods.

The Random Forest feature importance analysis showed that Gold Price and India VIX were among the most important features used by the model.

These results suggest that the selected indicators may contain useful information for identifying volatility patterns. However, the overall predictive performance, especially in identifying high-volatility periods, remains limited.

### Visualisations

**1. Monthly NIFTY 50 Returns**

![NIFTY 50 Returns](results/nifty_returns.png)

**2. Rolling Three-Month Volatility**

![NIFTY Volatility](results/nifty_volatility.png)

**3. Correlation Heatmap**

![Correlation Heatmap](results/correlation_heatmap.png)

**4. Model Performance Comparison**

![Model Comparison](results/model_comparison.png)

**5. Random Forest Feature Importance**

![Feature Importance](results/feature_importance.png)

### Confusion Matrices

The confusion matrices show the classification performance of each model on the test dataset.

**Logistic Regression**

![Logistic Regression Confusion Matrix](results/confusion_matrix_Logistic_Regression.png)

**Decision Tree**

![Decision Tree Confusion Matrix](results/confusion_matrix_Decision_Tree.png)

**Random Forest**

![Random Forest Confusion Matrix](results/confusion_matrix_Random_Forest.png)

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- VS Code

## Project Structure

```text
Stock-Market-Volatility-ML/
│
├── data/
│   └── 2. Data File.xlsx
│
├── notebooks/
│   ├── 01_data_understanding.py
│   ├── 02_exploratory_analysis.py
│   └── 03_machine_learning.py
│
├── results/
│   ├── confusion_matrix_Decision_Tree.png
│   ├── confusion_matrix_Logistic_Regression.png
│   ├── confusion_matrix_Random_Forest.png
│   ├── correlation_heatmap.png
│   ├── cpu_index.png
│   ├── feature_importance.csv
│   ├── feature_importance.png
│   ├── gold_price.png
│   ├── gpr_index.png
│   ├── india_vix.png
│   ├── mccc_index.png
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   ├── nifty_returns.png
│   ├── nifty_volatility.png
│   ├── oil_price.png
│   ├── stock_returns.csv
│   ├── stock_returns_with_volatility.csv
│   └── test_predictions.csv
│
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/saishanmukhiangara/Stock-Market-Volatility-ML.git
```

### 2. Navigate to the project folder

```bash
cd Stock-Market-Volatility-ML
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

For Windows PowerShell, activate it using:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install the required libraries

```bash
pip install -r requirements.txt
```

### 5. Run the Python scripts in order

```bash
python notebooks/01_data_understanding.py
python notebooks/02_exploratory_analysis.py
python notebooks/03_machine_learning.py
```

The generated graphs, evaluation metrics and prediction results will be saved in the `results` folder.

## Limitations and Future Scope

- The dataset contains a limited number of monthly observations.
- The models show limited performance in identifying high-volatility periods.
- The analysis is based on historical data, and market behaviour may change over time.
- Future improvements could include experimenting with additional features, different prediction periods and other machine learning algorithms.

## Conclusion

This project provided an opportunity to apply machine learning concepts to a real-world financial dataset. Through data preprocessing, exploratory analysis and classification models, we studied the relationship between economic indicators and future stock market volatility.

Although the models showed limited predictive performance, the comparison helped us understand how different classification algorithms behave on financial time-series data and the challenges involved in predicting market volatility.

---

**Course:** Foundations of Machine Learning (FML)  
**Project:** Stock Market Volatility Prediction Using Machine Learning

**GitHub Repository:** [Stock-Market-Volatility-ML](https://github.com/saishanmukhiangara/Stock-Market-Volatility-ML)