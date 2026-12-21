# Movie Rating Prediction & Analysis

## Project Overview
This project explores the factors influencing movie ratings using machine learning and statistical modeling. Using the Movie Industry dataset from Kaggle, we developed and compared three predictive models to evaluate how features such as production budget, box office gross, runtime, genre, and number of votes relate to movie ratings.

The primary objective was to identify which modeling approach could most accurately predict a movie's rating while exploring relationships between movie characteristics.

## Models & Methodology

Three machine learning approaches were implemented:

1. **XGBoost Regression**
   - Gradient boosting model designed to capture complex, nonlinear relationships.
   - Included hyperparameter tuning and 5-fold cross-validation.
   - Generated feature importance analysis.

2. **K-Means Clustering & Linear Regression**
   - Grouped movies into five clusters based on numerical features.
   - Applied Principal Component Analysis (PCA) to visualize movie groupings.
   - Used cluster assignments as an additional feature in a linear regression model.

3. **Ridge Regression**
   - Used linear regression for initial feature selection.
   - Applied L2 regularization to reduce overfitting.
   - Used cross-validation to identify the optimal regularization parameter.

Models were evaluated using Root Mean Squared Error (RMSE), with an 80/20 training and testing split.

## Model Performance

| Model | RMSE |
|---|---:|
| XGBoost Regression | **0.0744** |
| K-Means + Linear Regression | 0.7652 |
| Ridge Regression | 0.8938 |

XGBoost achieved the best predictive performance, demonstrating a stronger ability to capture nonlinear relationships within the dataset.

## Repository Structure

## Repository Structure

```text
Movies Model (Capstone)/
│
├── data/
│   ├── raw/
│   │   └── movies.csv
│   │
│   └── visuals/
│       ├── Cluster_Graph.png
│       ├── Ridge_Coefficient_Path.png
│       └── Ridge_Cross_Validation_Error.png
│
├── src/
│   └── models/
│       ├── XGBoost_Model.R
│       ├── KMeans_Model.R
│       └── Ridge_Regression.R
│
├── Final Report.pdf
└── README.md
```

## Technologies & Libraries

- **Language:** R
- **Machine Learning:** XGBoost, glmnet, caret
- **Data Manipulation:** tidyverse, dplyr, data.table
- **Visualization:** ggplot2, ggfortify, corrplot
- **Statistical Methods:** Linear Regression, Ridge Regression, K-Means Clustering, PCA

## Future Improvements

Potential improvements include incorporating social media sentiment, movie release timing, and additional contextual features. Another area of exploration is retraining XGBoost without the number of votes to evaluate how well other features independently predict movie ratings.

## Authors

**Liam Hooks & Advait Iyer**

Penn State University
