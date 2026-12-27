# Stock Market Volatility Prediction Using Machine Learning

## About the Project

Stock market volatility refers to how much stock prices change over a period of time. It is an important aspect of understanding market behaviour, especially during uncertain economic conditions.

In this project, we try to identify periods of high and low stock market volatility using machine learning. We use historical NIFTY 50 data along with different economic and geopolitical indicators such as the CPU Index, GPR Index, Gold Price, Oil Price and India VIX.

We first explore the dataset and study the patterns in stock market returns and the selected indicators. After that, we train three machine learning models and compare their performance.

This project was done as part of the **Foundations of Machine Learning (FOML)** course.

## Objectives

The main objectives of this project are:

- To study historical NIFTY 50 returns and volatility.
- To explore the relationship between economic indicators and stock market behaviour.
- To apply machine learning models to classify high- and low-volatility periods.
- To compare the performance of different classification algorithms.
- To understand which input features are considered important by the models.

## Dataset

The dataset used in this project was obtained from Mendeley Data:

[Climate Policy Uncertainty and Indian Sectoral Indices](https://data.mendeley.com/datasets/fm3jtpss4d/1)

The downloaded Excel file contains two sheets:

**1. Dependent Variables**

Contains daily values of different NIFTY sectoral indices.

**2. Independent Variables**

Contains monthly data for the following variables:

- CPU Index
- MCCC Index
- NIFTY 50
- GPR Index
- Oil Price
- Gold Price
- India VIX

For our machine learning analysis, we use the monthly NIFTY 50 values and the corresponding economic and geopolitical indicators from the Independent sheet.

The dataset covers December 2006 to June 2024.

## Methodology

The project was completed in the following stages.

### 1. Data Understanding and Preprocessing

- Loaded the Excel dataset and inspected its sheets and columns.
- Checked for missing values and duplicate dates.
- Converted date and numerical columns into appropriate formats.
- Calculated monthly NIFTY 50 log returns.

### 2. Exploratory Data Analysis

We explored the data using different plots to understand the movement of NIFTY 50 returns and the selected indicators.

The analysis includes:

- Monthly NIFTY 50 returns.
- Rolling three-month volatility.
- Trends in economic and geopolitical indicators.
- Correlation between the different variables.

### 3. Feature Preparation

To predict future volatility, we calculated the standard deviation of NIFTY 50 returns over the next three months.

The target variable was divided into two categories using the median future volatility calculated from the training data:

- **High Volatility:** Future volatility is above the median threshold.
- **Low Volatility:** Future volatility is at or below the median threshold.

We used the previous month's values of the selected indicators and NIFTY 50 returns as input features.

### 4. Machine Learning Models

We implemented and compared the following three classification algorithms:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

The dataset was divided chronologically into training and testing sets, maintaining the original order of observations. A gap of three observations was kept between the training and testing sets to reduce overlap between future-volatility target windows.

### 5. Model Evaluation

The models were evaluated using the following metrics:

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

These metrics helped us compare the models and understand how well they identified high- and low-volatility periods.

## Results and Discussion

The performance of the three models on the test dataset is shown below.

| Model | Accuracy | Balanced Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 71.43% | 48.39% | 0% | 0% | 0% |
| Decision Tree | 71.43% | 60.12% | 44.44% | 36.36% | 40% |
| Random Forest | 64.29% | 46.48% | 16.67% | 9.09% | 11.76% |

Among the three models, Decision Tree gave the best overall results based on balanced accuracy, precision, recall and F1 score.

Logistic Regression achieved 71.43% accuracy but did not identify any high-volatility cases in the test data. Random Forest also had difficulty identifying high-volatility periods.

This shows that predicting stock market volatility using the selected indicators is not straightforward.

### Feature Importance

We also examined the feature importance values obtained from the Random Forest model.

Gold Price and India VIX had the highest importance scores, followed by Oil Price, MCCC Index and GPR Index.

These values show how much the Random Forest model relied on each feature while making predictions. They do not necessarily indicate a causal relationship with stock market volatility.

### Visualisations

The following plots were generated during the exploratory analysis and model evaluation.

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

The confusion matrices show the predictions made by each model on the test dataset.

**Logistic Regression**

![Logistic Regression Confusion Matrix](results/confusion_matrix_Logistic_Regression.png)

**Decision Tree**

![Decision Tree Confusion Matrix](results/confusion_matrix_Decision_Tree.png)

**Random Forest**

![Random Forest Confusion Matrix](results/confusion_matrix_Random_Forest.png)

## Technologies Used

The following tools and libraries were used:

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

The generated graphs, model evaluation results and prediction files will be saved in the `results` folder.

## Limitations and Future Scope

There are a few limitations in this project:

- The dataset contains a limited number of monthly observations.
- The models had difficulty identifying high-volatility periods.
- The analysis is based on historical data, and stock market behaviour may change over time.
- The model performance could be explored further using additional features and different prediction periods.

In the future, we could experiment with other machine learning algorithms and additional economic indicators to see whether the prediction results can be improved.

## Conclusion

Through this project, we explored how machine learning can be applied to stock market volatility prediction.

We started by analysing NIFTY 50 returns and different economic indicators, followed by training and comparing three classification models.

Among the models tested, Decision Tree performed relatively better. However, all three models had limitations in identifying high-volatility periods.

This project helped us understand the process of applying machine learning to real-world financial data, along with some of the challenges involved in making predictions using historical market information.

---

**Course:** Foundations of Machine Learning (FOML)  
**Project:** Stock Market Volatility Prediction Using Machine Learning

**GitHub Repository:** [Stock-Market-Volatility-ML](https://github.com/saishanmukhiangara/Stock-Market-Volatility-ML)