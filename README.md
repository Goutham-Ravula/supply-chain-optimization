# Supply Chain Optimization: Predicting Late Deliveries

![License](https://img.shields.io/badge/license-MIT-blue)

This repository contains a supply chain analytics and machine learning project that measures the business impact of late deliveries, identifies their root causes, and predicts whether an order will be delivered late at the time it is placed. The project combines business analysis, exploratory data visualization, feature engineering and a comparison of multiple classification models, including an ensemble method.

## Table of Contents
1. [Introduction](#introduction)
2. [Dataset](#dataset)
3. [Project Objectives](#project-objectives)
4. [Data Processing](#data-processing)
5. [Business Impact Analysis](#business-impact-analysis)
6. [Exploratory Data Analysis](#exploratory-data-analysis)
7. [Feature Engineering](#feature-engineering)
8. [Algorithms Used](#algorithms-used)
9. [Ensemble Method](#ensemble-method)
10. [Model Comparison](#model-comparison)
11. [Project Conclusion](#project-conclusion)
12. [License](#license)

## Introduction
On-time delivery is one of the most important measures of supply chain performance. Late deliveries reduce customer satisfaction, increase support costs and put repeat business at risk. For a company shipping thousands of orders across the world, understanding why orders arrive late is the first step towards fixing the problem.

This project analyzes the supply chain of DataCo Global, a company selling clothing, sporting goods and electronic supplies. It first measures how much of the business is affected by late deliveries, then explores the patterns behind those delays, and finally builds machine learning models that predict whether an order will be late using only the information available when the order is placed.

## Dataset
The dataset used for this project is the DataCo Smart Supply Chain dataset, sourced from [[Kaggle]](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis). It contains **180,519 orders** placed between **January 2015 and January 2018**, with **53 columns** covering:

1. **Order Information:** Order date, order region, order status, payment type and sales value.
2. **Shipping Information:** Shipping mode, scheduled shipping days, actual shipping days and delivery status.
3. **Product Information:** Product name, category, department and price.
4. **Customer Information:** Customer segment, city, country and state.
5. **Financial Information:** Profit per order, discounts and profit ratio.
6. **Target Variable:** `Late_delivery_risk`, which is 1 if an order was delivered late and 0 otherwise.

## Project Objectives
1. **Business Impact Analysis:** Measure how many orders are delivered late and how much profit is tied to those orders.

2. **Root Cause Analysis:** Identify which shipping modes, product categories and order patterns are linked to late deliveries.

3. **Feature Engineering:** Create time-based and profit-based features that may help explain delays.

4. **Leakage Prevention:** Make sure the models only use information that is known when an order is placed, so the predictions are realistic.

5. **Algorithm Implementation:** Train and compare a diverse set of classification algorithms.

6. **Ensemble Method:** Combine the individual models through a soft-voting classifier.

7. **Business Recommendations:** Turn the findings into practical actions for reducing late deliveries.

## Data Processing

### 1. Handling Missing Values
   - `Product Description` was completely empty (100%) and `Order Zipcode` was 86% empty, so both columns were dropped.
   - `Customer Lname` and `Customer Zipcode` had only a handful of missing values. Since these columns were not needed for the analysis, they were dropped instead of removing any orders.

### 2. Removing Unnecessary Columns
   - Personal and placeholder columns such as customer names, email, password, street and product image URL were removed, as they do not help with predicting delays. The email and password values were already masked in the dataset.

### 3. Duplicates
   - The dataset was checked for duplicate rows, and none were found.

### 4. Date Conversion
   - The order date and shipping date columns were converted from text to datetime format, so that time-based features could be extracted.

## Business Impact Analysis
Before building any models, the project measures the size of the late-delivery problem:

- **54.8%** of all orders were delivered late.
- These late orders account for **54% of total profit** (about **$2.14M** of **$3.97M**).
- Late orders arrive **1.62 days late on average**, and no order was more than **4 days late**.

This shows that late delivery is not a small edge case but affects the majority of the business. The delays themselves are short, which points to unrealistic delivery promises rather than major logistics failures.

## Exploratory Data Analysis
The exploratory analysis includes the following visualizations:

- **Distribution of Delivery Delays:** A histogram of how many days past due late orders arrived.
- **Profit at Risk by Product Category:** A bar chart of the top 10 categories by profit tied to late deliveries. Fishing, Cleats and Camping & Hiking carry the most profit at risk.
- **Late Delivery Rate by Shipping Mode:** A bar chart comparing late rates across shipping modes, along with a table of scheduled and actual shipping days.
- **Profitability vs. Sales:** A scatter plot of a 2,000-order sample, color coded by delivery status, showing that late orders are spread evenly across all sales and profit levels.

### Shipping Mode Analysis
Shipping mode turned out to be the clearest driver of late deliveries:

| Shipping Mode | Scheduled Days | Actual Days (avg) | Late Rate |
|---|---|---|---|
| First Class | 1 | 2.0 | 95.3% |
| Second Class | 2 | 4.0 | 76.6% |
| Same Day | 0 | 0.5 | 45.7% |
| Standard Class | 4 | 4.0 | 38.1% |

The premium shipping modes promise delivery times that the operation consistently fails to meet, while Standard Class is the most reliable because its schedule matches how long shipping actually takes.

## Feature Engineering

### 1. Time-Based Features
   - `Order_Day_of_Week`, `Order_Hour` and `Order_Month` were extracted from the order date.
   - `Is_Weekend` flags orders placed on a Saturday or Sunday.

### 2. Profit and Delay Features
   - `Profit_Margin_Pct`: Profit as a percentage of the order's sales value.
   - `SLA_Gap`: Actual shipping days minus scheduled shipping days.
   - `Relative_Delay`: The SLA gap divided by the scheduled shipping days.
   - `High_Value_High_Risk`: Flags orders in the top 25% by sales value that were also delivered late.

`SLA_Gap`, `Relative_Delay` and `High_Value_High_Risk` depend on the actual delivery outcome, so they were used **for analysis only** and not as model inputs.

### 3. Category Late Rate
   - `Category_Late_Rate` is the historical late-delivery rate of each product category. It was calculated from the **training data only** and then applied to the test data, to prevent information from the test set leaking into training.

### 4. Encoding
   - Label encoding was applied to the categorical features: payment type, customer segment, order region, shipping mode, product category and day of the week.

### 5. Train-Test Split
   - The data was split 80/20 into training and testing sets, stratified so that both sets have the same share of late orders.

## Algorithms Used
The models were trained on 11 features that are all known at the time an order is placed.

1. **Logistic Regression:**
   - A simple linear model used as a baseline. The features were standardized first, so the model's coefficients could be compared with each other.

2. **Decision Tree:**
   - A tree of decision rules, limited to a depth of 5 so that it can be visualized as a flowchart of the logic behind late deliveries.

3. **Random Forest:**
   - An ensemble of 100 decision trees, each trained on a random sample of the data, which makes it more stable than a single tree.

4. **XGBoost:**
   - A gradient boosting algorithm that builds trees one after another, with each new tree correcting the mistakes of the previous ones.

Feature importance charts were created for Logistic Regression, Random Forest and XGBoost to identify the main drivers of delivery delays.

## Ensemble Method
After training the four models, they were combined into a **soft-voting classifier**. Soft voting averages the predicted probabilities of every model and selects the class with the highest average probability, which allows more confident models to have a stronger influence on the final prediction.

## Model Comparison
All models were evaluated on the same test set of 36,104 orders. Along with accuracy, the comparison includes **precision** and **recall** for late orders, and the **ROC AUC** score.

| Model | Accuracy | Precision (Late) | Recall (Late) | F1 (Late) | ROC AUC |
|---|---|---|---|---|---|
| XGBoost | 72.1% | 85.5% | 59.1% | 0.699 | 0.783 |
| Voting Ensemble | 72.0% | 85.7% | 58.9% | 0.698 | 0.782 |
| Random Forest | 72.0% | 85.7% | 58.9% | 0.698 | 0.793 |
| Decision Tree | 72.0% | 85.3% | 59.1% | 0.699 | 0.774 |
| Logistic Regression | 69.0% | 78.7% | 59.5% | 0.678 | 0.727 |

## Project Conclusion
In conclusion, this project shows that late deliveries affect more than half of DataCo's orders and over half of its profit. The analysis traced the problem to a clear root cause: the premium shipping modes promise delivery times that the operation cannot meet. First Class orders are scheduled for 1 day but take 2, and Second Class orders are scheduled for 2 days but take 4.

The tree-based models and the ensemble all reached about **72% accuracy**, with about **85% precision** for late orders. A simple rule of *"First Class and Second Class orders will be late"* already reaches 69.5% accuracy on its own, which confirms that shipping mode explains most of what can be predicted at the time an order is placed. Shipping mode and scheduled shipping days together account for about **81%** of the Random Forest's feature importance and **89%** of XGBoost's.

### Additional Findings:
  - **Order Hour:** Orders placed after 12 PM are late about 58% of the time, compared with about 52% for morning orders.
  - **Payment Type:** Transfer orders have a lower late rate (48.5%), but only because every cancelled order in the dataset was paid by transfer, and cancelled orders count as "not late".

### Business Recommendations:
  - Reset delivery promises for premium shipping. First Class should be scheduled for 2 days and Second Class for 4 days to match actual performance, or capacity should be added so the current promises can be met.
  - Prioritize high-profit categories such as Fishing, Cleats and Camping & Hiking when allocating faster shipping capacity.
  - Investigate afternoon orders, as the higher late rate after 12 PM suggests a same-day processing cut-off is being missed.
  - Use the model to flag high-risk orders at checkout, so customers can be given a realistic delivery date or the order can be prioritized in the warehouse.

### Limitations:
  - The features known at order time explain only part of the problem, which limits how accurate the models can be.
  - Cancelled orders are counted as "not late", which slightly distorts patterns such as payment type.
  - Recall for late orders is 59%, meaning about 4 in 10 late orders are not caught.
  - The models were not tuned, and label encoding is a simplification for Logistic Regression.

### Suggestions for Improvement:
  - Add data on warehouses, carriers, stock levels and order volume, which would likely improve predictions considerably.
  - Tune the tree-based models with GridSearchCV or RandomizedSearchCV.
  - Lower the decision threshold to catch more late orders, if missing a late order is more costly than a false alarm.
  - Exclude cancelled orders, or model them as a separate outcome.

### Real-world Impact:
  - Setting realistic delivery promises could sharply reduce the share of orders that are classed as late, improving customer satisfaction without any change to logistics.
  - Flagging high-risk orders early allows the business to act before a delay happens, rather than after.
  - Inaccurate predictions could lead to unnecessary priority handling for orders that would have arrived on time, or missed opportunities to prevent delays.

## License
![License](https://img.shields.io/badge/license-MIT-blue)

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
