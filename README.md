# Project 3: EV Charging Demand Prediction and Usage Pattern Analysis

## Project Overview

This project focuses on analyzing Electric Vehicle (EV) charging sessions, identifying charging usage patterns, and predicting EV charging demand using Machine Learning techniques.

The project explores how different factors influence EV charging demand, including:

- Charger Type
- Charging Location
- Charger Company
- Charging Time
- Previous Charging Usage Patterns

**Domain:** Electric Vehicles (EV) and Sustainable Transportation

---

## 📂 Dataset Description

- **Dataset:** Public EV Charging Records
- **Format:** CSV
- **Number of Records:** Approximately 72,000 charging sessions

### Key Features

| Column Name | Description |
|---|---|
| UserID | Unique identifier of the EV user |
| ChargerID | Unique identifier of the charging station |
| ChargerCompany | Company providing the charger |
| Location | Charging station location |
| ChargerType | Type of EV charger |
| StartDatetime | Charging session start time |
| EndDatetime | Charging session end time |
| Duration | Total charging session duration |
| Demand | Charging demand value |

---

## 🔄 Project Workflow

1. Data Understanding
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Regression Model Development
6. Classification Model Development
7. Model Explainability (SHAP and LIME)
8. Interactive Streamlit Dashboard

---

## 🛠️ Project Implementation

### 1. Data Cleaning and Preprocessing
- Remove duplicate records.
- Handle missing values.
- Correct data types.
- Convert date and time columns into appropriate datetime formats.
- Prepare the dataset for analysis and modelling.

### 2. Exploratory Data Analysis (EDA)
Analyze EV charging patterns based on:

- Charging demand by location.
- Demand distribution across charger types.
- Charging patterns by company.
- Hourly and daily charging trends.
- Monthly and weekend usage patterns.

### 3. Feature Engineering

Extract meaningful features from the existing dataset:

- Hour
- Day
- Month
- Day of the Week
- Weekend Flag
- Time of Day
- Previous Usage Features

### 4. Regression – Charging Demand Prediction

Develop regression models to predict EV charging demand using historical charging records.

**Evaluation Metrics:**
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### 5. Classification – Charging Demand Classification

Classify charging sessions into two categories:

- **High Demand**
- **Normal Demand**

The median demand value is used as the classification threshold.

**Evaluation Metrics:**
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

### 6. Model Explainability

Use Explainable AI (XAI) techniques to understand model predictions.

- Feature Importance
- SHAP (SHapley Additive exPlanations)
- LIME (Local Interpretable Model-Agnostic Explanations)

These techniques help identify the factors that influence EV charging demand predictions.

### 7. Streamlit Dashboard

Develop an interactive dashboard to visualize EV charging patterns and model insights.

**Dashboard Features:**
- Key Performance Indicators (KPIs)
- Charging Demand Analysis
- Interactive Charts
- Location-Based Analysis
- Charger Type and Company Filters
- Charging Usage Trends

---

## 📁 Project Structure

```text
EV-Charging-Demand-Prediction/
│
├── code.ipynb
├── app.py
