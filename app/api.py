"""FastAPI wrapper for the Movie Recommender inference logic."""

import pickle
from pathlib import Path
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel


# ── Load artifacts ────────────────────────────────────────────────────────────
BASE = Path(__file__).parent
movies     = pickle.load(open(BASE / 'movie_list.pkl',  'rb'))
similarity = pickle.load(open(BASE / 'similarity.pkl', 'rb'))


# ── Schemas ───────────────────────────────────────────────────────────────────
class RecommendationItem(BaseModel):
    rank:       int
    title:      str
    movie_id:   int
    similarity: float


class RecommendationResponse(BaseModel):
    query:           str
    recommendations: List[RecommendationItem]


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title='Movie Recommender API',
    description='Content-based movie recommendations powered by TMDB metadata.',
    version='1.0.0'
)


@app.get('/health')
def health():
    return {'status': 'ok', 'num_movies': len(movies)}


@app.get('/movies', response_model=List[str])
def list_movies():
    """Return all movie titles in the catalog."""
    return sorted(movies['title'].tolist())


@app.get('/recommend', response_model=RecommendationResponse)
def recommend(
    movie: str = Query(..., description='Exact movie title'),
    n:     int = Query(5, ge=1, le=20, description='Number of recommendations')
):
    matches = movies[movies['title'] == movie]
    if matches.empty:
        # try a case-insensitive search and return suggestions
        suggestions = movies[
            movies['title'].str.lower().str.contains(movie.lower())
        ]['title'].head(5).tolist()
        raise HTTPException(
            status_code=404,
            detail={
                'error': f'Movie "{movie}" not found.',
                'did_you_mean': suggestions
            }
        )

    idx       = matches.index[0]
    distances = sorted(enumerate(similarity[idx]), key=lambda x: x[1], reverse=True)
    top_n     = distances[1 : n + 1]

    recs = []
    for rank, (i, score) in enumerate(top_n, 1):
        row = movies.iloc[i]
        recs.append(RecommendationItem(
            rank=rank,
            title=row['title'],
            movie_id=int(row['movie_id']),
            similarity=round(float(score), 4)
        ))

    return RecommendationResponse(query=movie, recommendations=recs)


if __name__ == '__main__':
    uvicorn.run('api:app', host='0.0.0.0', port=8000, reload=True)
