import streamlit as st
import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬")

st.title("Movie Recommendation System")
st.write("Select a movie to find similar movies.")

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("tmdb_5000_movies.csv")
    df["overview"] = df["overview"].fillna("")

    stop_words = ENGLISH_STOP_WORDS

    def clean_text(text):
        text = text.lower()
        text = re.sub(r"[^a-z\s]", " ", text)
        words = text.split()
        words = [word for word in words if word not in stop_words]
        return " ".join(words)

    df["clean_text"] = df["overview"].apply(clean_text)

    return df

df = load_data()

# TF-IDF vectorization
tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

tfidf_matrix = tfidf.fit_transform(df["clean_text"])

# Recommendation function
def recommend(item_name, top_n=5):

    movie_index = df[df["title"] == item_name].index[0]

    similarity_scores = cosine_similarity(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    similar_indices = similarity_scores.argsort()[::-1][1:top_n + 1]

    recommendations = df.iloc[similar_indices]["title"].tolist()

    return recommendations

# Movie selection dropdown
movie_name = st.selectbox(
    "Choose a Movie",
    df["title"].tolist()
)

# Recommendation button
if st.button("Get Recommendations"):

    recommendations = recommend(movie_name)

    st.subheader("Recommended Movies")

    for i, movie in enumerate(recommendations, start=1):
        st.write(f"{i}. {movie}")