
import os
import re
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "fake_news_pipeline_v2.pkl"
)

model = joblib.load(MODEL_PATH)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


test_news = [
    {
        "name": "Atal Pension Yojana",
        "text": """The Atal Pension Yojana has crossed a major
        milestone, with gross enrolments surpassing 10 crore.
        The Government of India announced this achievement."""
    },
    {
        "name": "Digital Census",
        "text": """India's Census 2027 is being conducted digitally
        for the first time. The exercise also provides citizens
        with an option for self-enumeration."""
    },
    {
        "name": "College examination claim",
        "text": """The Government of India has announced that all
        college examinations across the country will be permanently
        cancelled. Every university student will automatically
        receive a degree without examinations."""
    },
    {
        "name": "Smartphone battery claim",
        "text": """Scientists have developed a smartphone battery
        that can operate continuously for 25 years without charging.
        The technology will be introduced worldwide next month."""
    }
]


print("\n========== TRUTHGUARD AI MODEL V2 TEST ==========\n")

for item in test_news:

    cleaned_news = clean_text(item["text"])

    prediction = model.predict([cleaned_news])[0]
    probabilities = model.predict_proba([cleaned_news])[0]

    result = "Real News" if prediction == 1 else "Fake News"
    confidence = max(probabilities) * 100

    print("News:", item["name"])
    print("Prediction:", result)
    print("Model score:", f"{confidence:.2f}%")
    print("-" * 50)

print("\nTesting completed!")
