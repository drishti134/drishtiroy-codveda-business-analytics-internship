#Codveda Technologies — Business Analytics Internship (Drishti Roy)

This repo contains my submissions for the Codveda Technologies Business Analytics internship.

Two tasks completed:

Level 1, Task 3 — Exploratory Data Analysis (EDA)
Level 3, Task 2 — Risk Analysis & Fraud Detection

Level 1 – Task 3: Exploratory Data Analysis
Folder: level-1-task-3-eda/ Dataset: Boston Housing dataset (provided by Codveda)
Explores the housing dataset to find patterns and relationships between features and house prices (MEDV).

What it covers:
Statistical summary (mean, median, mode, standard deviation)
Outlier/anomaly detection using the IQR method
Visualizations — price distribution, boxplot, RM vs. price scatter plot, correlation heatmap
Simple linear regression (RM → MEDV) to quantify the relationship between average rooms and price

Run it:
bash
cd level-1-task-3-eda
python eda.py

Output: cleaned_house_data.csv

Level 3 – Task 2: Risk Analysis & Fraud Detection
Folder: level-3-task-2-risk-analysis/ Dataset: Telecom customer churn dataset (provided by Codveda)
No fraud label exists in this dataset, so customer churn is used as a proxy for account risk — the assumption being that an account leaving is a signal something went wrong (billing, service issues, etc.).

What it covers:

Anomaly detection (high spending accounts via 3σ rule, frequent complaints via customer service call count)
Rule-based risk scoring model (Low / Medium / High risk tiers)
Machine learning model (Random Forest) trained to predict risk, evaluated with a classification report and ROC-AUC
Feature importance to identify top risk drivers
A recommended-action layer that turns model output into next steps per risk tier, plus a rough cost/benefit estimate for outreach (illustrative numbers, not real cost data)

Run it:
bash
cd level-3-task-2-risk-analysis
python risk_analysis.py

Output: risk_analysis_output.csv

Requirements
pandas
numpy
matplotlib
seaborn
scikit-learn

Install with:
bash
pip install pandas numpy matplotlib seaborn scikit-learn

Notes
Datasets used are the ones provided by Codveda Technologies as part of the internship task list.
The $20 outreach cost figure in the risk analysis script is illustrative for demonstration purposes, not based on real business data.
