import bentoml
from bentoml.io import JSON
import pandas as pd
import joblib
import os

# Get the BentoML model object
svd_model = bentoml.picklable_model.get("svd_model:latest")

# Load other data files as artifacts
cosine_sim_matrix = joblib.load("bentoml_models/cosine_sim_matrix.pkl")
movies_df = pd.read_csv("bentoml_models/processed_movies.csv")
ratings_df = pd.read_csv("bentoml_models/processed_ratings.csv")
indices = pd.Series(movies_df.index, index=movies_df['title']).drop_duplicates()

# Define the BentoML service
service = bentoml.Service(name="movie_recommender")

# Hybrid recommendation logic
def get_hybrid_recommendations(user_id, movies_df, ratings_df, svd_model_runner, cosine_sim_matrix, num_recommendations=10):
    all_movie_ids = movies_df['movieId'].tolist()
    rated_movies = ratings_df[ratings_df['userId'] == user_id]['movieId'].tolist()
    unrated_movies = list(set(all_movie_ids) - set(rated_movies))
    
    predictions = [
        (svd_model_runner.predict_run(user_id, movie_id).est, movie_id)
        for movie_id in unrated_movies
    ]
    predictions.sort(key=lambda x: x[0], reverse=True)
    
    top_collaborative_movies = [p[1] for p in predictions[:num_recommendations]]
    
    if rated_movies:
        top_rated_movie_id = ratings_df[ratings_df['userId'] == user_id].sort_values(by='rating', ascending=False).iloc[0]['movieId']
        top_rated_movie_index = movies_df[movies_df['movieId'] == top_rated_movie_id].index[0]
        
        sim_scores = list(enumerate(cosine_sim_matrix[top_rated_movie_index]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        similar_movie_indices = [i[0] for i in sim_scores[1:num_recommendations+1]]
        top_content_based_movies = movies_df.iloc[similar_movie_indices]['movieId'].tolist()
    else:
        top_content_based_movies = []

    combined_recommendations = list(set(top_collaborative_movies + top_content_based_movies))
    
    recommended_titles = [
        {"movieId": mid, "title": movies_df[movies_df['movieId'] == mid]['title'].iloc[0]}
        for mid in combined_recommendations[:num_recommendations]
    ]

    return recommended_titles

@service.api(input=JSON(), output=JSON())
async def predict(input_data):
    user_id = input_data.get("user_id")
    if user_id is None:
        return {"error": "user_id is required."}

    # Pass the runner object to the recommendation function
    recommendations = get_hybrid_recommendations(
        user_id,
        movies_df,
        ratings_df,
        svd_model.to_runner(), # to_runner() is called inside the api function
        cosine_sim_matrix
    )
    
    return {"user_id": user_id, "recommendations": recommendations}