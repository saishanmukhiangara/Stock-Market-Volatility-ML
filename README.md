
# Stock Market Volatility Prediction Using Machine Learning

## About the Project

Stock market prices keep changing, and the amount of variation is not the same every month. Some periods are relatively stable, while others experience large price movements.

In this project, I explored whether machine learning models can be used to identify periods of high and low volatility in the NIFTY 50 index. I used historical market returns along with economic and geopolitical indicators to build and compare different classification models.

This project was completed as part of the **Foundations of Machine Learning (FOML)** course.

## Dataset

The dataset was obtained from Mendeley Data:

[Climate Policy Uncertainty and Indian Sectoral Indices](https://data.mendeley.com/datasets/fm3jtpss4d/1)

The Excel file contains two sheets:

- **Dependent:** Daily stock market sector index values.
- **Independent:** Monthly economic indicators and NIFTY 50 values.

For this project, the machine learning analysis uses the monthly observations from the Independent sheet.

The variables used include:

- CPU Index
- MCCC Index
- GPR Index
- Oil Price
- Gold Price
- India VIX
- NIFTY 50 returns

The dataset covers December 2006 to June 2024.

## Objectives

- Study the behaviour of NIFTY 50 returns over time.
- Calculate historical and future volatility.
- Explore the relationship between market volatility and economic indicators.
- Build classification models to identify high- and low-volatility periods.
- Compare the performance of different machine learning models.

## Methodology

### 1. Data Understanding and Preprocessing

The Excel dataset was loaded using Pandas. The relevant columns were checked, dates were converted into datetime format, and numerical values were prepared for analysis.

Monthly NIFTY 50 log returns were calculated using:

\[
R_t = \ln\left(\frac{P_t}{P_{t-1}}\right)\times 100
\]

where \(P_t\) represents the NIFTY 50 value for the current month.

### 2. Exploratory Data Analysis

The following visualisations were created:

- Monthly NIFTY 50 returns.
- Rolling three-month volatility.
- Trends in economic and geopolitical indicators.
- Correlation heatmap.

These plots helped in understanding the behaviour of the data before applying machine learning models.

### 3. Feature Preparation and Target Creation

The standard deviation of NIFTY 50 returns over the next three months was used to represent future volatility.

The input features were shifted by one month so that previous-month information was used for prediction.

Future volatility was divided into two classes using the median volatility of the training data:

- **0 – Low Volatility:** Volatility at or below the training median.
- **1 – High Volatility:** Volatility above the training median.

### 4. Training and Testing

The data was divided chronologically, with approximately 80% used for training and the remaining observations used for testing.

A three-observation gap was maintained between the training and testing sets to reduce overlap between the future-volatility target windows.

The median threshold was calculated using only the training data.

### 5. Machine Learning Models

Three classification algorithms were implemented:

- Logistic Regression
- Decision Tree
- Random Forest

StandardScaler was used with Logistic Regression. The tree-based models were trained using the prepared features directly.

### 6. Model Evaluation

The models were evaluated using:

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Results

The model comparison produced the following results:

| Model | Accuracy | Balanced Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 71.43% | 48.39% | 0.00 | 0.00 | 0.00 |
| Decision Tree | 71.43% | 60.12% | 0.44 | 0.36 | 0.40 |
| Random Forest | 64.29% | 46.48% | 0.17 | 0.09 | 0.12 |

The Decision Tree performed relatively better than the other models in terms of balanced accuracy and F1 score.

Although Logistic Regression achieved 71.43% accuracy, it failed to identify high-volatility observations correctly. This shows why accuracy alone may not be sufficient for evaluating a classification model.

The results also indicate that identifying high-volatility periods is challenging with the selected features and available data.

## Feature Importance

The Random Forest model was used to examine the relative importance of the input features.

Gold Price had the highest feature importance, followed by India VIX and Oil Price.

These values show how the Random Forest used the features during prediction. They do not establish a causal relationship with stock market volatility.

![Feature Importance](results/feature_importance.png)

## Visualisations

### NIFTY 50 Returns

![NIFTY Returns](results/nifty_returns.png)

### Rolling Volatility

![NIFTY Volatility](results/nifty_volatility.png)

### Correlation Heatmap

![Correlation Heatmap](results/correlation_heatmap.png)

### Model Comparison

![Model Comparison](results/model_comparison.png)

### Confusion Matrices

**Logistic Regression**

![Logistic Regression](results/confusion_matrix_Logistic_Regression.png)

**Decision Tree**

![Decision Tree](results/confusion_matrix_Decision_Tree.png)

**Random Forest**

![Random Forest](results/confusion_matrix_Random_Forest.png)

## What I Learned

Working on this project helped me understand how machine learning can be applied to a financial time-series problem.

I learned how to prepare historical data, calculate returns and volatility, and align input features with a future prediction target.

One thing I noticed while comparing the models was that a higher accuracy score does not always mean that a model is better at identifying the class we are interested in.

The project also gave me practical experience with data visualisation, model evaluation and working with Scikit-learn.

## Limitations and Future Scope

- The dataset contains a limited number of monthly observations.
- The models did not identify high-volatility periods consistently.
- The results depend on the selected indicators and prediction window.
- The models were evaluated using one chronological train-test split.

In the future, the analysis could be extended by considering additional features, testing different prediction windows and evaluating the models over multiple time periods.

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
├── data/
│   └── 2. Data File.xlsx
├── notebooks/
│   ├── 01_data_understanding.py
│   ├── 02_exploratory_analysis.py
│   └── 03_machine_learning.py
├── results/
├── .gitignore
├── requirements.txt
└── README.md
```

## How to Run

Clone the repository:

```bash
git clone https://github.com/saishanmukhiangara/Stock-Market-Volatility-ML.git
cd Stock-Market-Volatility-ML
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the Python scripts in the following order:

```bash
python notebooks/01_data_understanding.py
python notebooks/02_exploratory_analysis.py
python notebooks/03_machine_learning.py
```

The generated plots and result files are saved in the results folder.

## Conclusion

This project explored the use of machine learning for classifying NIFTY 50 market volatility. Among the three models tested, the Decision Tree gave relatively better results based on balanced accuracy and F1 score.

However, the models still had difficulty identifying high-volatility periods. The project helped demonstrate the importance of proper data preparation, time-based splitting and selecting suitable evaluation metrics when working with financial data.

**Course:** Foundations of Machine Learning (FOML)

**Project:** Stock Market Volatility Prediction Using Machine Learning

**GitHub Repository:** https://github.com/saishanmukhiangara/Stock-Market-Volatility-ML
