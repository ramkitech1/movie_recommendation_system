import sys
from pathlib import Path
import streamlit as st
import joblib


BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from src.recommender import recommend

MODEL_PATH = BASE_DIR / "model" / "similarity.pkl"


df, similarity = joblib.load(MODEL_PATH)

st.title("Movie Recommendation System")

movie = st.selectbox("Select Movie", df["title"].values)

if st.button("Recommend"):

    recs = recommend(movie, df, similarity)

    st.subheader("Recommended Movies")

    for r in recs:
        st.write(r)