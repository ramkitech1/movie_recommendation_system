from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def build_similarity_matrix(features):

    tfidf = TfidfVectorizer(stop_words="english")

    tfidf_matrix = tfidf.fit_transform(features)

    similarity = cosine_similarity(tfidf_matrix)

    return similarity


def recommend(movie_name, df, similarity):

    movie_index = df[df["title"] == movie_name].index[0]

    scores = list(enumerate(similarity[movie_index]))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    scores = scores[1:6]

    movie_indices = [i[0] for i in scores]

    return df["title"].iloc[movie_indices].tolist()