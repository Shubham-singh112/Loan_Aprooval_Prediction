#import Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

import warnings
warnings.filterwarnings('ignore')
import os
os.makedirs('outputs/plots', exist_ok=True)
sns.set_theme(style='whitegrid')
print('All libraries imported successfully!')


#Load Dataset
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data'

column_names = [
    'checking_account', 'duration', 'credit_history', 'purpose',
    'credit_amount', 'savings_account', 'employment', 'installment_rate',
    'personal_status', 'other_debtors', 'residence_since', 'property',
    'age', 'other_installments', 'housing', 'existing_credits',
    'job', 'num_dependents', 'telephone', 'foreign_worker', 'target'
]

df_full = pd.read_csv(url, sep=' ', header=None, names=column_names)

selected_cols = [
    'duration', 'credit_amount', 'installment_rate',
    'residence_since', 'age', 'existing_credits',
    'checking_account', 'credit_history', 'purpose', 'target'
]
df = df_full[selected_cols].copy()

df['target'] = df['target'].map({1: 0, 2: 1})

print('Dataset loaded successfully!')
print(f'Shape: {df.shape}')
df.head(10)

#  Exploratory Data Analysis (EDA)

print('Shape:', df.shape)
print('\nColumn Names:', df.columns.tolist())
df.info()
df.describe()

print('Missing Values in Each Column:')
print(df.isnull().sum())
print(f'\nTotal Missing Values: {df.isnull().sum().sum()}')


print('Target Variable Distribution:')
print(df['target'].value_counts())
print('\n0 = Good Credit (Loan Approved)')
print('1 = Bad Credit (Loan Rejected)')



# Data Visualization


plt.figure(figsize=(6, 4))
sns.countplot(x='target', data=df, palette=['#2ecc71', '#e74c3c'])
plt.title('Loan Approval Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Target (0 = Good, 1 = Bad)')
plt.ylabel('Count')
plt.xticks([0, 1], ['Good Credit', 'Bad Credit'])
plt.tight_layout()
plt.savefig('outputs/plots/countplot.png', dpi=300, bbox_inches='tight')
plt.show()


numerical_cols = ['duration', 'credit_amount', 'age', 'installment_rate', 'existing_credits', 'residence_since']

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()

for i, col in enumerate(numerical_cols):
    axes[i].hist(df[col], bins=20, color='#3498db', edgecolor='white')
    axes[i].set_title(f'Distribution of {col}', fontweight='bold')
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('Frequency')

plt.suptitle('Histograms of Numerical Features', fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('outputs/plots/histograms.png', dpi=300, bbox_inches='tight')
plt.show()


plt.figure(figsize=(9, 6))
corr = df[numerical_cols + ['target']].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, square=True, cbar_kws={'shrink': 0.8})
plt.title('Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/plots/heatmap.png', dpi=300, bbox_inches='tight')
plt.show()


# Data Cleaning

print('Before cleaning:', df.shape)

df.dropna(inplace=True)

df.drop_duplicates(inplace=True)

print('After cleaning:', df.shape)
print('Missing values remaining:', df.isnull().sum().sum())
print('Duplicate rows remaining:', df.duplicated().sum())

# Data Preprocessing

# print(X.columns)

df_encoded = df.copy()

le = LabelEncoder()
categorical_cols = ['checking_account', 'credit_history', 'purpose']
for col in categorical_cols:
    df_encoded[col] = le.fit_transform(df_encoded[col])

X = df_encoded.drop('target', axis=1)
y = df_encoded['target']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

print('Feature Matrix Shape:', X_scaled.shape)
print('Target Shape:', y.shape)
X_scaled.head()


# Train-Test Split (80% Train / 20% Test)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f'Training set size : {X_train.shape[0]} samples')
print(f'Testing set size  : {X_test.shape[0]} samples')
print(f'\nTraining target distribution:\n{y_train.value_counts()}')

# Model Building — Logistic Regression

model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print('Model trained successfully!')
print(f'Training Accuracy: {model.score(X_train, y_train)*100:.2f}%')
print(f'Testing Accuracy : {model.score(X_test, y_test)*100:.2f}%')

# Model Evaluation

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)

print('=' * 40)
print('       MODEL EVALUATION RESULTS')
print('=' * 40)
print(f'  Accuracy  : {accuracy*100:.2f}%')
print(f'  Precision : {precision*100:.2f}%')
print(f'  Recall    : {recall*100:.2f}%')
print(f'  F1 Score  : {f1*100:.2f}%')
print('=' * 40)
print('\nClassification Report:')
print(classification_report(y_test, y_pred, target_names=['Good Credit', 'Bad Credit']))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Good Credit', 'Bad Credit'],
            yticklabels=['Good Credit', 'Bad Credit'],
            linewidths=1, linecolor='white')
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('Actual Label', fontsize=12)
plt.tight_layout()
plt.savefig('outputs/plots/confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()




plt.figure(figsize=(7, 5))
sns.scatterplot(
    x='age',
    y='credit_amount',
    hue='target',
    data=df,
    palette={0: '#2ecc71', 1: '#e74c3c'}
)

plt.title('Age vs Credit Amount', fontsize=14, fontweight='bold')
plt.xlabel('Age')
plt.ylabel('Credit Amount')
plt.legend(title='Target', labels=['Good Credit', 'Bad Credit'])
plt.tight_layout()
plt.savefig('outputs/plots/scatter_age_credit.png', dpi=300)
plt.show()


plt.figure(figsize=(7, 5))
sns.scatterplot(
    x='duration',
    y='credit_amount',
    hue='target',
    data=df,
    palette={0: '#3498db', 1: '#e74c3c'}
)

plt.title('Duration vs Credit Amount', fontsize=14, fontweight='bold')
plt.xlabel('Loan Duration')
plt.ylabel('Credit Amount')
plt.legend(title='Target', labels=['Good Credit', 'Bad Credit'])
plt.tight_layout()
plt.savefig('outputs/plots/scatter_duration_credit.png', dpi=300)
plt.show()



plt.figure(figsize=(8, 5))
sns.boxplot(x='target', y='credit_amount', data=df)

plt.title('Credit Amount vs Target')
plt.tight_layout()
plt.savefig('outputs/plots/boxplot.png')
plt.show()

plt.figure(figsize=(8, 5))
sns.lineplot(x=df.index, y='credit_amount', data=df)

plt.title('Credit Amount Trend')
plt.tight_layout()
plt.savefig('outputs/plots/lineplot.png')
plt.show()

















