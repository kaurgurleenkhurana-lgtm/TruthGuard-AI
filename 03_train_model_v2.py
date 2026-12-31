
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "outputs", "processed_news.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading processed dataset...")

data = pd.read_csv(DATA_PATH)

required_columns = {"cleaned_content", "label"}

if not required_columns.issubset(data.columns):
    raise ValueError(
        "Dataset must contain cleaned_content and label columns."
    )

data = data.dropna(subset=["cleaned_content", "label"])

data["cleaned_content"] = (
    data["cleaned_content"].astype(str).str.strip()
)

data = data[data["cleaned_content"].str.len() > 0]

data["label"] = pd.to_numeric(
    data["label"], errors="raise"
).astype(int)

if not set(data["label"].unique()).issubset({0, 1}):
    raise ValueError("Labels must be 0 (Fake) or 1 (Real).")

data = data.drop_duplicates(
    subset=["cleaned_content"]
).reset_index(drop=True)

X = data["cleaned_content"]
y = data["label"]

print("Total records:", len(data))
print("Fake records:", (y == 0).sum())
print("Real records:", (y == 1).sum())


# ==========================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# ==========================================

print("\nSplitting dataset...")

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_validation, X_test, y_validation, y_test = (
    train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )
)

print("Training records:", len(X_train))
print("Validation records:", len(X_validation))
print("Testing records:", len(X_test))


# ==========================================
# 4. WORD + CHARACTER TF-IDF
# ==========================================

def create_features():

    word_features = TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2,
        sublinear_tf=True
    )

    character_features = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=30000,
        min_df=2,
        sublinear_tf=True
    )

    return FeatureUnion([
        ("word_tfidf", word_features),
        ("character_tfidf", character_features)
    ])


# ==========================================
# 5. DEFINE MODELS
# ==========================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1500,
        C=2.0,
        random_state=42
    ),

    "Linear SVM": CalibratedClassifierCV(
        estimator=LinearSVC(
            C=1.0,
            random_state=42
        ),
        method="sigmoid",
        cv=3
    ),

    "Multinomial Naive Bayes": MultinomialNB(
        alpha=0.5
    )

}


# ==========================================
# 6. TRAIN AND VALIDATE MODELS
# ==========================================

results = []
trained_models = {}

print("\n========== MODEL COMPARISON ==========")

for model_name, classifier in models.items():

    print("\nTraining:", model_name)

    pipeline = Pipeline([
        ("features", create_features()),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    validation_predictions = pipeline.predict(
        X_validation
    )

    accuracy = accuracy_score(
        y_validation,
        validation_predictions
    )

    precision = precision_score(
        y_validation,
        validation_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_validation,
        validation_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_validation,
        validation_predictions,
        zero_division=0
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    trained_models[model_name] = pipeline

    print("Validation Accuracy:", round(accuracy * 100, 2), "%")
    print("Validation Precision:", round(precision, 4))
    print("Validation Recall:", round(recall, 4))
    print("Validation F1:", round(f1, 4))


# ==========================================
# 7. COMPARE MODELS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n========== VALIDATION RESULTS ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "model_comparison_v2.csv"),
    index=False
)


# ==========================================
# 8. SELECT BEST MODEL
# ==========================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nSelected model:", best_model_name)


# ==========================================
# 9. FINAL TEST EVALUATION
# ==========================================

print("\nEvaluating selected model on test data...")

test_predictions = best_model.predict(X_test)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

test_precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

report = classification_report(
    y_test,
    test_predictions,
    labels=[0, 1],
    target_names=["Fake News", "Real News"],
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
)

print("\n========== FINAL TEST RESULTS ==========")
print("Best Model:", best_model_name)
print("Accuracy:", round(test_accuracy * 100, 2), "%")
print("Precision:", round(test_precision, 4))
print("Recall:", round(test_recall, 4))
print("F1 Score:", round(test_f1, 4))

print("\nClassification Report:")
print(report)

print("\nConfusion Matrix:")
print(cm)


# ==========================================
# 10. SAVE MODEL V2
# ==========================================

model_path = os.path.join(
    MODEL_DIR,
    "fake_news_pipeline_v2.pkl"
)

joblib.dump(best_model, model_path)

print("\nModel V2 saved successfully!")
print("Saved at:", model_path)


# ==========================================
# 11. SAVE FINAL REPORT
# ==========================================

report_path = os.path.join(
    OUTPUT_DIR,
    "model_evaluation_v2.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("TRUTHGUARD AI - MODEL V2\n\n")

    file.write("MODEL COMPARISON\n")
    file.write(results_df.to_string(index=False))

    file.write("\n\nBEST MODEL: " + best_model_name)

    file.write(
        f"\n\nTest Accuracy: {test_accuracy * 100:.2f}%"
    )

    file.write(
        f"\nTest Precision: {test_precision:.4f}"
    )

    file.write(
        f"\nTest Recall: {test_recall:.4f}"
    )

    file.write(
        f"\nTest F1 Score: {test_f1:.4f}"
    )

    file.write("\n\nCLASSIFICATION REPORT\n")
    file.write(report)

    file.write("\nCONFUSION MATRIX\n")
    file.write(str(cm))


print("\nEvaluation report saved successfully!")
print("\nMODEL V2 TRAINING COMPLETED!")
