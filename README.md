# Employee Attrition Prediction

##  Overview

This project focuses on building a machine learning model to predict **employee attrition** using a comprehensive dataset of employee information. The primary goal is to identify factors that contribute to employees leaving the company, enabling proactive measures to improve retention.

The analysis follows a standard data science pipeline, including:
- **Data Exploration:** Initial analysis of the dataset to understand its structure and identify key features.
- **Feature Engineering:** Creating new, more powerful features from existing data to enhance the model's predictive capability.
- **Preprocessing:** Handling data quality issues such as class imbalance and outliers.
- **Model Building:** Training and evaluating a **Logistic Regression** model using an `imblearn` pipeline and `GridSearchCV` for optimal performance.
- **Insights:** Identifying the most important features that influence the likelihood of employee attrition.

***

## Key Findings & Feature Importance

The final model successfully identified several key factors influencing attrition risk. The following features were found to be the most important, ranked by the absolute value of their coefficients:

1.  `OverTime_Yes`: Employees working overtime have a significantly higher risk of attrition.
2.  `JobRole_Laboratory Technician`: This specific job role is strongly associated with an increased risk of leaving.
3.  `IncomeLevel_VeryHigh`: Interestingly, employees in the very high income bracket show a higher risk of attrition.
4.  `Department_Research & Development`: Working in the R&D department significantly decreases attrition risk.
5.  `JobRole_Research Director`: This senior role is a powerful indicator of decreased attrition risk.
6.  `BusinessTravel_Travel_Rarely`: Employees who travel rarely are at a higher risk of attrition compared to those who travel more frequently.
7.  `EducationField_Other`: Having an "Other" education field decreases the risk of attrition.
8.  `AgeGroup_Middle`: Employees in the middle age group (30-40) are less likely to leave.
9.  `SatisfactionScore`: A composite score of job, relationship, and environment satisfaction shows a strong negative correlation with attrition.
10. `FrequentTraveler`: A binary indicator for frequent business travel shows a higher risk of attrition.
11. `AgeGroup_Young` & `AgeGroup_Senior`: These age groups are associated with a decreased risk of attrition.
12. `JobRole_Sales Representative`: This role is associated with a higher risk of attrition.
13. `MonthlyIncome`: Unsurprisingly, a higher monthly income decreases the risk of attrition.
14. `Age`: Older employees, in general, are less likely to leave.
15. `YearsSinceLastPromotion`: This is a positive indicator for attrition risk.

***

## Model Performance

The model was evaluated using a test set that was balanced via BorderlineSMOTE during training. The optimal threshold for predictions was chosen based on maximizing the **F1 score**, a metric well-suited for imbalanced classification problems.

| Metric | Score |
| :--- | :--- |
| Accuracy | 0.8537 |
| Precision | 0.5417 |
| Recall | 0.5532 |
| **F1 Score** | **0.5474** |
| **ROC AUC** | **0.8109** |

These scores indicate that the model performs well, with a strong ability to identify and differentiate between employees who will stay and those who will leave, making it a valuable tool for HR teams.

***

## Files

- `notebook.ipynb`: The main Jupyter notebook containing the full data analysis, model training, and evaluation code.
- `attrition_model_pipeline.pkl`: The trained machine learning pipeline saved using `joblib`. This file can be used to make predictions on new data without retraining the model.

***
