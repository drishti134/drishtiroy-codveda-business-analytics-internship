import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

file_path = 'house Prediction Data Set.csv'
cols = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS',
        'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV']

try:
    df = pd.read_csv(file_path, sep=r'\s+', names=cols, engine='python')
except Exception as e:
    print("couldn't load file:", e)
    exit()

print(df.head())
df.info()

# missing values check
print(df.isnull().sum())

num_cols = df.select_dtypes(include=[np.number]).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

before = len(df)
df.drop_duplicates(inplace=True)
after = len(df)
print(f"dropped {before-after} dupes")
print("nulls left:", df.isnull().sum().sum())

# describe() doesn't give mode by default so pulling it separately and
# joining it onto the rest of the summary table
mode_vals = df.mode().iloc[0]
stats = df.describe().T[['mean', '50%', 'std', 'min', 'max']].rename(columns={'50%': 'median'})
stats['mode'] = mode_vals
print(stats)


print("\noutlier count per column (IQR method):")
outlier_counts = {}
for col in num_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
    outlier_counts[col] = n_outliers

outlier_summary = pd.Series(outlier_counts).sort_values(ascending=False)
print(outlier_summary)


sns.set_theme(style="whitegrid")
price_col = 'MEDV'

plt.figure(figsize=(8, 5))
sns.histplot(df[price_col], kde=True, color='teal')
plt.title('House Price Distribution (MEDV in $1000s)')
plt.xlabel('Price ($1000s)')
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
sns.boxplot(x=df[price_col], color='lightseagreen')
plt.title('MEDV Outliers (Boxplot)')
plt.xlabel('Price ($1000s)')
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="RM", y=price_col, alpha=0.7, color='coral')
plt.title('Rooms vs Price')
plt.xlabel('Avg Rooms (RM)')
plt.ylabel('Price ($1000s)')
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 8))
corr = df.corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()


# REGRESSION


X = df[['RM']]
y = df['MEDV']

reg = LinearRegression()
reg.fit(X, y)
pred = reg.predict(X)

r2 = r2_score(y, pred)
print(f"\nRM -> MEDV regression")
print(f"slope: {reg.coef_[0]:.2f}")
print(f"intercept: {reg.intercept_:.2f}")
print(f"r2 score: {r2:.3f}")
# r2 around 0.48 means rooms alone explains less than half the variance in
# price, so its a real relationship but far from the only thing driving price

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x='RM', y='MEDV', alpha=0.6, color='coral')
plt.plot(X, pred, color='darkred', linewidth=2, label='regression line')
plt.title('RM vs MEDV with Regression Line')
plt.xlabel('Avg Rooms (RM)')
plt.ylabel('Price ($1000s)')
plt.legend()
plt.tight_layout()
plt.show()

df.to_csv('cleaned_house_data.csv', index=False)
print("saved cleaned data for task 2")