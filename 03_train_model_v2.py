"""TruthGuard AI - train Model V2 (Calibrated Linear SVM).

Needs: outputs/processed_news.csv (columns cleaned_content,label; 0=Fake, 1=Real)
Optional: outputs/extra_news.csv (columns text,label) - your own verified news
"""
import os
import random
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)
random.seed(42)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Remove publisher "fingerprints" so the model cannot simply learn
# "contains Reuters = Real, otherwise = Fake".
def remove_source_markers(text):
    text = re.sub(r"^.{0,150}?\breuters\b", " ", text.lower())
    text = re.sub(r"\bpic twitter com \w+", " ", text)
    text = re.sub(
        r"\b(reuters|featured image|getty images|st century wire|"
        r"century wire|read more|via)\b", " ", text
    )
    return re.sub(r"\s+", " ", text).strip()


# A random short passage (15-50 words), like the text typed into the app.
def short_passage(text):
    words = text.split()
    length = random.randint(15, 50)
    start = 0
    if random.random() < 0.5:
        start = random.randint(0, max(0, len(words) - length))
    return " ".join(words[start:start + length])


print("Loading dataset...")
data = pd.read_csv(os.path.join(OUTPUT_DIR, "processed_news.csv"))
data = data.dropna(subset=["cleaned_content", "label"])
data["text"] = data["cleaned_content"].astype(str).map(remove_source_markers)
data = data[data["text"].str.len() > 0].drop_duplicates(subset=["text"])
data["label"] = data["label"].astype(int)

train, test = train_test_split(
    data, test_size=0.20, random_state=42, stratify=data["label"]
)

# Train on the first 200 words of each article AND one short passage from it.
long_texts = train["text"].map(lambda t: " ".join(t.split()[:200]))
X_train = pd.concat([long_texts, train["text"].map(short_passage)])
y_train = pd.concat([train["label"], train["label"]])

extra_path = os.path.join(OUTPUT_DIR, "extra_news.csv")
if os.path.exists(extra_path):
    extra = pd.read_csv(extra_path).dropna(subset=["text", "label"])
    X_train = pd.concat([X_train, extra["text"].map(clean_text)])
    y_train = pd.concat([y_train, extra["label"].astype(int)])
    print("Extra records added:", len(extra))

model = Pipeline([
    ("features", FeatureUnion([
        ("word_tfidf", TfidfVectorizer(
            max_features=30000, ngram_range=(1, 2), stop_words="english",
            min_df=2, sublinear_tf=True, dtype=np.float32)),
        ("character_tfidf", TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), max_features=30000,
            min_df=2, sublinear_tf=True, dtype=np.float32)),
    ])),
    ("classifier", CalibratedClassifierCV(
        estimator=LinearSVC(C=1.0, random_state=42),
        method="sigmoid", cv=3)),
])

print("Training (this can take a few minutes)...")
model.fit(X_train, y_train)

report = ""
for name, texts in [("FULL ARTICLES", test["text"]),
                    ("SHORT PASSAGES", test["text"].map(short_passage))]:
    probabilities = model.predict_proba(texts)
    predictions = model.classes_[probabilities.argmax(axis=1)]
    report += f"\n===== TEST: {name} =====\n"
    report += classification_report(
        test["label"], predictions, target_names=["Fake", "Real"], digits=4)
    report += str(confusion_matrix(test["label"], predictions)) + "\n"
    for limit in (0.95, 0.80):
        sure = probabilities.max(axis=1) >= limit
        accuracy = (predictions[sure] == test["label"].values[sure]).mean()
        report += (f"Limit {limit:.2f}: answers {sure.mean():.1%} of items, "
                   f"{accuracy:.1%} of those correct\n")

print(report)
with open(os.path.join(OUTPUT_DIR, "model_evaluation_v2.txt"), "w",
          encoding="utf-8") as file:
    file.write(report)

model_path = os.path.join(MODEL_DIR, "fake_news_pipeline_v2.pkl")
if os.path.exists(model_path):
    os.replace(model_path, model_path + ".backup")
joblib.dump(model, model_path, compress=3)
print("Model saved:", model_path)
