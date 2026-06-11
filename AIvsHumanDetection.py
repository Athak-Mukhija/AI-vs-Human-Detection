import pandas as pd
import numpy as np
import json
import requests
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from scipy.sparse import hstack

DATA_LIMIT = 5000

def download_file(url, filename):
    response = requests.get(url)
    with open(filename, "wb") as f:
        f.write(response.content)

download_file(
    "https://openaipublic.blob.core.windows.net/gpt-2/output-dataset/v1/webtext.test.jsonl",
    "human.jsonl"
)

download_file(
    "https://openaipublic.blob.core.windows.net/gpt-2/output-dataset/v1/small-117M.test.jsonl",
    "ai.jsonl"
)

print("Datasets downloaded successfully")

human_texts = []
with open("human.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        human_texts.append(json.loads(line)["text"])

ai_texts = []
with open("ai.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        ai_texts.append(json.loads(line)["text"])

human_texts = human_texts[:DATA_LIMIT]
ai_texts = ai_texts[:DATA_LIMIT]

human_df = pd.DataFrame({
    "text": human_texts,
    "label": 0
})

ai_df = pd.DataFrame({
    "text": ai_texts,
    "label": 1
})

df = pd.concat([human_df, ai_df], ignore_index=True)

df_balanced = (
    df.groupby("label")
      .sample(min(len(human_df), len(ai_df)), random_state=42)
      .reset_index(drop=True)
)

print("Dataset Shape:", df_balanced.shape)

nltk.download("stopwords")
nltk.download("wordnet")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    tokens = text.split()

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if len(word) > 2
    ]

    return " ".join(tokens)

df_balanced["processed_text"] = (
    df_balanced["text"]
    .apply(preprocess_text)
)

df_balanced = (
    df_balanced[
        df_balanced["text"].str.len() > 100
    ]
)

df_balanced = (
    df_balanced.sample(
        frac=1,
        random_state=42
    )
)

X = df_balanced["processed_text"]
y = df_balanced["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train Size:", len(X_train))
print("Test Size:", len(X_test))

word_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=20000
)

char_vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 4),
    max_features=8000
)

X_train_word = word_vectorizer.fit_transform(X_train)
X_test_word = word_vectorizer.transform(X_test)

X_train_char = char_vectorizer.fit_transform(X_train)
X_test_char = char_vectorizer.transform(X_test)

X_train_tfidf = hstack([
    X_train_word,
    X_train_char
])

X_test_tfidf = hstack([
    X_test_word,
    X_test_char
])

print("TF-IDF Shape:", X_train_tfidf.shape)

lr = LogisticRegression(
    max_iter=3000,
    C=1.5,
    class_weight="balanced",
    solver="liblinear"
)

lr.fit(X_train_tfidf, y_train)

svm = LinearSVC(
    C=1,
    max_iter=10000
)

svm.fit(X_train_tfidf, y_train)

rf = RandomForestClassifier(
    n_estimators=150,
    max_depth=25,
    random_state=42
)

rf.fit(X_train_tfidf, y_train)

nb = MultinomialNB()

nb.fit(X_train_tfidf, y_train)

y_pred_lr = lr.predict(X_test_tfidf)
y_pred_svm = svm.predict(X_test_tfidf)
y_pred_rf = rf.predict(X_test_tfidf)
y_pred_nb = nb.predict(X_test_tfidf)

def evaluate_model(name, y_true, y_pred):
    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall:", recall_score(y_true, y_pred))
    print("F1 Score:", f1_score(y_true, y_pred))

print("MODEL COMPARISON")

evaluate_model(
    "Logistic Regression",
    y_test,
    y_pred_lr
)

evaluate_model(
    "SVM",
    y_test,
    y_pred_svm
)

evaluate_model(
    "Random Forest",
    y_test,
    y_pred_rf
)

evaluate_model(
    "Naive Bayes",
    y_test,
    y_pred_nb
)

results = pd.DataFrame({
    "Model": ["LR", "SVM", "RF", "NB"],
    "Accuracy": [
        accuracy_score(y_test, y_pred_lr),
        accuracy_score(y_test, y_pred_svm),
        accuracy_score(y_test, y_pred_rf),
        accuracy_score(y_test, y_pred_nb)
    ],
    "F1 Score": [
        f1_score(y_test, y_pred_lr),
        f1_score(y_test, y_pred_svm),
        f1_score(y_test, y_pred_rf),
        f1_score(y_test, y_pred_nb)
    ]
})

best_model = (
    results
    .sort_values(
        by="F1 Score",
        ascending=False
    )
    .iloc[0]
)

print("Best Model:")
print(best_model)

print(
    classification_report(
        y_test,
        y_pred_svm
    )
)

cm = confusion_matrix(
    y_test,
    y_pred_svm
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=["Human", "AI"],
    yticklabels=["Human", "AI"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.show()