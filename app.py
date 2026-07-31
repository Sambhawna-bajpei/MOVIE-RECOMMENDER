import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- Data ----------
movies = pd.DataFrame({
    "title": [
        "Interstellar", "Inception", "The Martian", "Arrival",
        "The Matrix", "Avatar", "Titanic", "The Notebook",
        "Avengers: Endgame", "Iron Man", "Jurassic Park", "The Dark Knight"
    ],
    "description": [
        "space science fiction astronauts future adventure",
        "science fiction dreams technology thriller mind bending",
        "space science fiction astronaut survival mars adventure",
        "science fiction aliens language space mystery",
        "science fiction technology artificial intelligence action",
        "science fiction space aliens adventure fantasy",
        "romance drama ship ocean historical tragedy",
        "romance relationship love drama emotional",
        "superhero action marvel time travel adventure",
        "superhero action technology marvel engineering",
        "dinosaurs science adventure action island",
        "superhero action crime batman thriller"
    ]
})

# ---------- Model (cached so it's built once) ----------
@st.cache_resource
def build_model(descriptions):
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(descriptions)
    similarity = cosine_similarity(matrix)
    return matrix, similarity


movie_matrix, similarity_matrix = build_model(movies["description"])


def recommend_movies(movie_title, number_of_recommendations=5):
    movie_index = movies.index[movies["title"] == movie_title][0]

    similarity_scores = list(enumerate(similarity_matrix[movie_index]))
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
    similarity_scores = [item for item in similarity_scores if item[0] != movie_index]

    recommendations = []
    for index, score in similarity_scores[:number_of_recommendations]:
        recommendations.append({
            "Movie": movies.iloc[index]["title"],
            "Similarity": round(score, 3)
        })

    return pd.DataFrame(recommendations)


# ---------- UI ----------
st.set_page_config(page_title="Movie Recommender", page_icon="🎬")

st.title("🎬 Movie Recommender")
st.write("Pick a movie you like, and get similar movies based on their descriptions (TF-IDF + cosine similarity).")

selected_movie = st.selectbox("Choose a movie:", movies["title"])
num_recs = st.slider("Number of recommendations:", min_value=1, max_value=10, value=5)

if st.button("Recommend"):
    results = recommend_movies(selected_movie, num_recs)
    st.subheader(f"Movies similar to '{selected_movie}':")
    st.dataframe(results, use_container_width=True, hide_index=True)

with st.expander("See all movies & descriptions"):
    st.dataframe(movies, use_container_width=True, hide_index=True)