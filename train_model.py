import joblib
from pathlib import Path
from src.preprocess import load_and_clean_data
from src.recommender import build_similarity_matrix

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "movies.csv"
MODEL_PATH = BASE_DIR / "model" / "similarity.pkl"

df = load_and_clean_data(DATA_PATH)

similarity = build_similarity_matrix(df["features"])

joblib.dump((df, similarity), MODEL_PATH)

print("Model trained and saved")