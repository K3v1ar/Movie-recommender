import os
import pandas as pd
import joblib
from sklearn.metrics.pairwise import linear_kernel
from surprise import Dataset, Reader, SVD
from surprise.model_selection import cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
import bentoml.picklable_model

def train_content_based_model(movies_df, tfidf_matrix):
    print("\nTraining Content-Based Recommender...")
    cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
    indices = pd.Series(movies_df.index, index=movies_df['title']).drop_duplicates()
    return cosine_sim, indices

def train_collaborative_filter(ratings_df):
    print("\nTraining Collaborative Filtering Model...")
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(ratings_df[['userId', 'movieId', 'rating']], reader)
    svd_model = SVD()
    trainset = data.build_full_trainset()
    svd_model.fit(trainset)
    cv_results = cross_validate(svd_model, data, measures=['RMSE', 'MAE'], cv=5, verbose=False)
    
    avg_rmse = cv_results['test_rmse'].mean()
    avg_mae = cv_results['test_mae'].mean()
    
    print("\nCross-validation results:")
    print(f"Average TEST_RMSE: {avg_rmse:.4f}")
    print(f"Average TEST_MAE: {avg_mae:.4f}")
    
    return svd_model

if __name__ == "__main__":
    print("Loading processed data...")
    if not os.path.exists("data/processed_movies.csv") or not os.path.exists("data/processed_ratings.csv"):
        print("Processed data not found. Please run prepare_data.py first.")
    else:
        movies = pd.read_csv("data/processed_movies.csv")
        ratings = pd.read_csv("data/processed_ratings.csv")

        movies['genres'] = movies['genres'].str.replace(' ', '|')
        movies['genres'] = movies['genres'].str.replace('|', ' ')
        tfidf = TfidfVectorizer(stop_words='english')
        tfidf_matrix = tfidf.fit_transform(movies['genres'])
        
        cosine_sim_matrix, movie_indices = train_content_based_model(movies, tfidf_matrix)
        svd_model = train_collaborative_filter(ratings)

        # Create a directory to store the models and data for BentoML
        bentoml_model_dir = "bentoml_models"
        if not os.path.exists(bentoml_model_dir):
            os.makedirs(bentoml_model_dir)

        # Save the SVD model to the directory
        bentoml.picklable_model.save_model(
            "svd_model", 
            svd_model,
        )
        
        # Save the other files directly to disk for inclusion in the Bento
        joblib.dump(cosine_sim_matrix, os.path.join(bentoml_model_dir, "cosine_sim_matrix.pkl"))
        movies.to_csv(os.path.join(bentoml_model_dir, "processed_movies.csv"), index=False)
        ratings.to_csv(os.path.join(bentoml_model_dir, "processed_ratings.csv"), index=False)

        print("\nModels and data saved successfully for BentoML.")