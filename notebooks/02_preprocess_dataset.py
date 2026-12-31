
import pandas as pd
import re
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load datasets
fake = pd.read_csv("dataset/Fake.csv")
real = pd.read_csv("dataset/True.csv")

# Assign labels
fake["label"] = 0
real["label"] = 1

# Combine both datasets
data = pd.concat([fake, real], ignore_index=True)

# Combine headline and article text
data["content"] = (
    data["title"].fillna("") + " " +
    data["text"].fillna("")
)

# Text cleaning function
def clean_text(text):
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove punctuation and special characters
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text

# Apply cleaning
data["cleaned_content"] = data["content"].apply(clean_text)

# Remove empty records and duplicate cleaned articles
data = data[data["cleaned_content"].str.len() > 0]
data = data.drop_duplicates(subset=["cleaned_content"])

# Keep required columns
data = data[["cleaned_content", "label"]]

# Shuffle records
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Save processed dataset
data.to_csv("outputs/processed_news.csv", index=False)

print("\n========== PREPROCESSING RESULTS ==========")
print("Total records:", len(data))
print("Fake articles:", (data["label"] == 0).sum())
print("Real articles:", (data["label"] == 1).sum())

print("\nSample cleaned article:")
print(data["cleaned_content"].iloc[0][:500])

print("\nLabel distribution:")
print(data["label"].value_counts())

print("\nProcessed dataset saved successfully!")
