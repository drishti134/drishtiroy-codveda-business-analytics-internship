import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

df = pd.read_csv('churn-bigml-80.csv')
print(f"loaded {len(df)} accounts")

# no fraud label in this dataset, so using churn as the closest available
# proxy for risk - assuming an account that left had some kind of problem
# serious enough to walk away over
df['Risk_Flag'] = df['Churn'].astype(int)

df['Total_Charge'] = (
    df['Total day charge'] + df['Total eve charge'] +
    df['Total night charge'] + df['Total intl charge']
)

# ANAMOLY DETECTION

charge_avg = df['Total_Charge'].mean()
charge_spread = df['Total_Charge'].std()
anomaly_cutoff = charge_avg + (3 * charge_spread)

df['High_Spend_Flag'] = (df['Total_Charge'] > anomaly_cutoff).astype(int)
df['Frequent_Complaint_Flag'] = (df['Customer service calls'] >= 4).astype(int)

print(f"\nanomaly cutoff (mean + 3 std): ${anomaly_cutoff:.2f}")
print(f"high spend accounts flagged: {df['High_Spend_Flag'].sum()}")
print(f"frequent complaint accounts flagged: {df['Frequent_Complaint_Flag'].sum()}")


#RISK SCORING
def score_account(row):
    points = 0
    points += 35 if row['Frequent_Complaint_Flag'] else 0
    points += 30 if row['High_Spend_Flag'] else 0
    points += 20 if row['International plan'] == 'Yes' else 0
    points += 15 if row['Total day minutes'] > 250 else 0
    return points

df['Risk_Score'] = df.apply(score_account, axis=1)
df['Risk_Tier'] = pd.cut(
    df['Risk_Score'],
    bins=[-1, 24, 49, 100],
    labels=['Low Risk', 'Medium Risk', 'High Risk']
)

print("\nrisk tier breakdown:")
print(df['Risk_Tier'].value_counts())


# MODEL
ignore_cols = ['State', 'International plan', 'Voice mail plan', 'Churn',
               'Risk_Flag', 'Risk_Tier', 'Risk_Score']

X = df.drop(columns=ignore_cols)
y = df['Risk_Flag']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7, stratify=y
)


clf = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=7)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]

print("\nmodel performance on test split:")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

#INFO
driver_scores = pd.Series(clf.feature_importances_, index=X.columns)
top_drivers = driver_scores.sort_values(ascending=False).head(8)

print("\nbiggest risk drivers according to the model:")
for name, val in top_drivers.items():
    print(f"  {name}: {val:.4f}")

sns.set_theme(style="whitegrid")
plt.figure(figsize=(9, 5))
sns.barplot(x=top_drivers.values, y=top_drivers.index, color='indianred')
plt.title('What the Model Weighs Most Heavily')
plt.xlabel('Relative Importance')
plt.tight_layout()
plt.show()


df['Model_Risk_Prob'] = clf.predict_proba(X)[:, 1]

def next_step(row):
    if row['Risk_Tier'] == 'High Risk':
        return 'Escalate - call within 48 hours'
    elif row['Risk_Tier'] == 'Medium Risk':
        return 'Add to watchlist, review monthly'
    else:
        return 'No action'

df['Next_Step'] = df.apply(next_step, axis=1)
print("\nrecommended next steps:")
print(df['Next_Step'].value_counts())

double_flagged = df[(df['Risk_Tier'] == 'High Risk') & (df['Model_Risk_Prob'] > 0.7)]
print(f"\n{len(double_flagged)} accounts flagged high risk by both the rule and the model (>70% confidence)")
print("these are the ones i'd act on first")

# rough budget scenario - NOTE: $20 per call and "full charge recovered if
# retained" are placeholder assumptions for illustration, not real numbers
cost_per_call = 20
high_risk_count = (df['Risk_Tier'] == 'High Risk').sum()
avg_charge_at_risk = df.loc[df['Risk_Tier'] == 'High Risk', 'Total_Charge'].mean()

total_outreach_cost = high_risk_count * cost_per_call
max_possible_savings = high_risk_count * avg_charge_at_risk

print(f"\nif we reached out to every high risk account:")
print(f"  estimated outreach cost: ${total_outreach_cost:,.2f}")
print(f"  max possible value retained: ${max_possible_savings:,.2f}")
print(f"  (illustrative numbers - not based on real cost data)")

df.to_csv('risk_analysis_output.csv', index=False)
print("\nsaved final output.csv")