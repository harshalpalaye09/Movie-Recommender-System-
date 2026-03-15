"""Streamlit frontend for the Movie Recommender System."""

import pickle
import requests
import os
import streamlit as st
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
TMDB_API_KEY = os.getenv('TMDB_API_KEY', '852fd91a47ae15e59e8b582274a320de')
POSTER_BASE  = 'https://image.tmdb.org/t/p/w500'

st.set_page_config(
    page_title='🎬 Movie Recommender',
    page_icon='🎬',
    layout='wide'
)

# ── Load artifacts ────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    movies     = pickle.load(open('movie_list.pkl',  'rb'))
    similarity = pickle.load(open('similarity.pkl',  'rb'))
    return movies, similarity

movies, similarity = load_artifacts()


# ── TMDB poster fetch ─────────────────────────────────────────────────────────
def fetch_poster(movie_id):
    try:
        url = f'https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}'
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        data = resp.json()
        path = data.get('poster_path')
        if path:
            return POSTER_BASE + path
    except Exception:
        pass
    # fallback placeholder
    return 'https://via.placeholder.com/200x300?text=No+Poster'


# ── Recommendation logic ──────────────────────────────────────────────────────
def recommend(movie_title, n=5):
    idx       = movies[movies['title'] == movie_title].index[0]
    distances = sorted(enumerate(similarity[idx]), key=lambda x: x[1], reverse=True)
    top_n     = distances[1 : n + 1]

    names, posters = [], []
    for i, _ in top_n:
        row = movies.iloc[i]
        names.append(row['title'])
        posters.append(fetch_poster(row['movie_id']))

    return names, posters


# ── UI ────────────────────────────────────────────────────────────────────────
st.title('🎬 Content-Based Movie Recommender')
st.markdown(
    'Select a movie you enjoy and we\'ll find 5 similar ones using '
    'metadata from **TMDB** (genres, cast, director, keywords, overview).'
)

movie_list = sorted(movies['title'].tolist())
selected   = st.selectbox('Choose a movie', movie_list)

if st.button('Get Recommendations', type='primary'):
    with st.spinner('Finding similar movies...'):
        names, posters = recommend(selected)

    st.subheader(f'Top 5 movies similar to "{selected}"')
    cols = st.columns(5)
    for col, name, poster in zip(cols, names, posters):
        with col:
            st.image(poster, use_column_width=True)
            st.caption(name)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown('---')
st.markdown(
    '<small>Model: CountVectorizer (5k features) + Cosine Similarity · '
    'Dataset: TMDB 5000 · Built as an end-to-end ML portfolio project</small>',
    unsafe_allow_html=True
)
