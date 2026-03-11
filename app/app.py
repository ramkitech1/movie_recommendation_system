import sys
import os
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from src.recommender import recommend

MODEL_PATH = BASE_DIR / "model" / "similarity.pkl"

df, similarity = joblib.load(MODEL_PATH)

movie = input("Enter Movie Name: ")

recs = recommend(movie, df, similarity)

print("\nRecommended Movies")

for r in recs:
    print(r)