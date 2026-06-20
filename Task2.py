

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
import re
import string

from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

sns.set_style("whitegrid")

# 2. LOAD DATASET

df = pd.read_csv("customer_support_tickets.csv")

print("=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)
print(df.head())

print("\nDataset Shape:", df.shape)

# 3. DATASET INFORMATION


print("\n")
print("=" * 60)
print("DATASET INFO")
print("=" * 60)
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

# 4. KEEP REQUIRED COLUMNS

df = df[[
    'Ticket Subject',
    'Ticket Description',
    'Product Purchased',
    'Ticket Type',
    'Ticket Priority'
]]

df.dropna(inplace=True)

print("\nRemaining Records:", len(df))

# 5. CLASS DISTRIBUTION

print("\nTicket Type Distribution")
print(df['Ticket Type'].value_counts())

print("\nTicket Priority Distribution")
print(df['Ticket Priority'].value_counts())

# 6. TEXT CLEANING

nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r'\d+', '', text)

    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    words = text.split()

    words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# 7. COMBINE TEXT COLUMNS

df['combined_text'] = (
        df['Ticket Subject'].astype(str)
        + " "
        + df['Ticket Description'].astype(str)
        + " "
        + df['Product Purchased'].astype(str)
)

df['combined_text'] = df['combined_text'].apply(clean_text)

print("\nSample Cleaned Text")
print(df['combined_text'].head())

# 8. EDA

plt.figure(figsize=(10,5))

sns.countplot(
    data=df,
    x='Ticket Type',
    order=df['Ticket Type'].value_counts().index
)

plt.title("Ticket Type Distribution")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


plt.figure(figsize=(8,5))

sns.countplot(
    data=df,
    x='Ticket Priority',
    order=df['Ticket Priority'].value_counts().index
)

plt.title("Priority Distribution")
plt.tight_layout()
plt.show()

# 9. TF-IDF FEATURE EXTRACTION

tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1,2)
)

X = tfidf.fit_transform(df['combined_text'])

# 10. CATEGORY CLASSIFICATION

print("\n")
print("=" * 60)
print("TICKET TYPE CLASSIFICATION")
print("=" * 60)

y_category = df['Ticket Type']

X_train_cat, X_test_cat, y_train_cat, y_test_cat = train_test_split(
    X,
    y_category,
    test_size=0.2,
    random_state=42
)

# LINEAR SVC

svm_cat = LinearSVC()

svm_cat.fit(X_train_cat, y_train_cat)

cat_pred_svm = svm_cat.predict(X_test_cat)

svm_accuracy = accuracy_score(
    y_test_cat,
    cat_pred_svm
)

print("\nLinearSVC Accuracy:")
print(svm_accuracy)

print("\nClassification Report")
print(
    classification_report(
        y_test_cat,
        cat_pred_svm
    )
)

# LOGISTIC REGRESSION


lr_cat = LogisticRegression(max_iter=1000)

lr_cat.fit(X_train_cat, y_train_cat)

cat_pred_lr = lr_cat.predict(X_test_cat)

lr_accuracy = accuracy_score(
    y_test_cat,
    cat_pred_lr
)

print("\nLogistic Regression Accuracy:")
print(lr_accuracy)

# NAIVE BAYES

nb_cat = MultinomialNB()

nb_cat.fit(X_train_cat, y_train_cat)

cat_pred_nb = nb_cat.predict(X_test_cat)

nb_accuracy = accuracy_score(
    y_test_cat,
    cat_pred_nb
)

print("\nNaive Bayes Accuracy:")
print(nb_accuracy)

# RANDOM FOREST


rf_cat = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_cat.fit(X_train_cat, y_train_cat)

cat_pred_rf = rf_cat.predict(X_test_cat)

rf_accuracy = accuracy_score(
    y_test_cat,
    cat_pred_rf
)

print("\nRandom Forest Accuracy:")
print(rf_accuracy)

# CATEGORY CONFUSION MATRIX


plt.figure(figsize=(10,8))

sns.heatmap(
    confusion_matrix(
        y_test_cat,
        cat_pred_svm
    ),
    annot=True,
    fmt='d'
)

plt.title("Category Classification Confusion Matrix")
plt.show()

# 11. PRIORITY PREDICTION


print("\n")
print("=" * 60)
print("PRIORITY PREDICTION")
print("=" * 60)

y_priority = df['Ticket Priority']

X_train_pr, X_test_pr, y_train_pr, y_test_pr = train_test_split(
    X,
    y_priority,
    test_size=0.2,
    random_state=42
)

svm_priority = LinearSVC()

svm_priority.fit(
    X_train_pr,
    y_train_pr
)

priority_pred = svm_priority.predict(
    X_test_pr
)

priority_accuracy = accuracy_score(
    y_test_pr,
    priority_pred
)

print("\nPriority Accuracy:")
print(priority_accuracy)

print("\nClassification Report")
print(
    classification_report(
        y_test_pr,
        priority_pred
    )
)

# PRIORITY CONFUSION MATRIX


plt.figure(figsize=(8,6))

sns.heatmap(
    confusion_matrix(
        y_test_pr,
        priority_pred
    ),
    annot=True,
    fmt='d'
)

plt.title("Priority Prediction Confusion Matrix")
plt.show()

# 12. MODEL COMPARISON

results = pd.DataFrame({

    'Model':[
        'LinearSVC',
        'Logistic Regression',
        'Naive Bayes',
        'Random Forest'
    ],

    'Accuracy':[
        svm_accuracy,
        lr_accuracy,
        nb_accuracy,
        rf_accuracy
    ]
})

print("\n")
print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    results.sort_values(
        by='Accuracy',
        ascending=False
    )
)

# 13. SAMPLE PREDICTION SYSTEM

print("\n")
print("=" * 60)
print("TESTING NEW SUPPORT TICKET")
print("=" * 60)

new_ticket = """
Payment deducted from my bank account
but subscription has not been activated.
"""

clean_ticket = clean_text(new_ticket)

ticket_vector = tfidf.transform(
    [clean_ticket]
)

predicted_category = svm_cat.predict(
    ticket_vector
)

predicted_priority = svm_priority.predict(
    ticket_vector
)

print("\nTicket:")
print(new_ticket)

print(
    "\nPredicted Category:",
    predicted_category[0]
)

print(
    "Predicted Priority:",
    predicted_priority[0]
)


# 14. BUSINESS CONCLUSIONS

print("\n")
print("=" * 60)
print("BUSINESS CONCLUSIONS")
print("=" * 60)

print("""
1. Support tickets can be automatically classified
   into categories using NLP and Machine Learning.

2. Priority prediction helps support teams
   identify urgent issues faster.

3. Automated ticket routing reduces manual work.

4. Faster ticket handling improves customer
   satisfaction and response time.

5. This system can be integrated into
   help-desk platforms to improve efficiency.
""")