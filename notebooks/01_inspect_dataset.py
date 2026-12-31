
import pandas as pd
import os

# Dataset paths
fake_path = "dataset/Fake.csv"
real_path = "dataset/True.csv"

# Check whether files exist
if not os.path.exists(fake_path):
    raise FileNotFoundError("Fake.csv not found in dataset folder")

if not os.path.exists(real_path):
    raise FileNotFoundError("True.csv not found in dataset folder")

# Load datasets
fake_news = pd.read_csv(fake_path)
real_news = pd.read_csv(real_path)

print("\n========== FAKE NEWS DATASET ==========")
print("Shape:", fake_news.shape)
print("\nFirst 5 records:")
print(fake_news.head())

print("\n========== REAL NEWS DATASET ==========")
print("Shape:", real_news.shape)
print("\nFirst 5 records:")
print(real_news.head())

print("\n========== COLUMN INFORMATION ==========")
print("Fake columns:", fake_news.columns.tolist())
print("Real columns:", real_news.columns.tolist())

print("\n========== MISSING VALUES ==========")
print("Fake news:")
print(fake_news.isnull().sum())

print("\nReal news:")
print(real_news.isnull().sum())

print("\n========== DATASET SUMMARY ==========")
print("Total fake news:", len(fake_news))
print("Total real news:", len(real_news))
print("Total records:", len(fake_news) + len(real_news))

print("\nDataset inspection completed successfully!")
