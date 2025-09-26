# prepare_data.py
import os
import zipfile
import requests
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

def download_and_extract_data(url, dest_folder="data"):
    """Downloads and extracts a zip file from a URL."""
    if not os.path.exists(dest_folder):
        os.makedirs(dest_folder)
        
    zip_file_path = os.path.join(dest_folder, "ml-latest-small.zip")
    
    print("Downloading MovieLens dataset...")
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()  # This will raise an HTTPError if the HTTP request returned an unsuccessful status code
        with open(zip_file_path, 'wb') as f:
            f.write(response.content)
        print("Download complete. Extracting...")
        with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
            zip_ref.extractall(dest_folder)
        print("Extraction complete.")
    except requests.exceptions.RequestException as e:
        print(f"Error downloading data: {e}")
        return False
    except zipfile.BadZipFile:
        print("Error: The downloaded file is not a valid zip file.")
        return False
    return True

def load_and_prepare_data(data_path="data/ml-latest-small"):
    """Loads and prepares the MovieLens data for modeling."""
    print("Loading data into Pandas DataFrames...")
    try:
        movies_df = pd.read_csv(os.path.join(data_path, 'movies.csv'))
        ratings_df = pd.read_csv(os.path.join(data_path, 'ratings.csv'))
    except FileNotFoundError:
        print(f"Error: CSV files not found in {data_path}. Please ensure data is downloaded and extracted.")
        return None, None, None, None
    
    # Let's perform some basic Exploratory Data Analysis (EDA)
    print("\n--- EDA on Movies DataFrame ---")
    print(movies_df.head())
    print("\nShape:", movies_df.shape)
    
    print("\n--- EDA on Ratings DataFrame ---")
    print(ratings_df.head())
    print("\nShape:", ratings_df.shape)
    
    # Feature engineering: TF-IDF on genres for the content-based model
    print("\nCreating TF-IDF vectors from genres...")
    movies_df['genres'] = movies_df['genres'].str.replace('|', ' ')
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies_df['genres'])
    
    print("TF-IDF matrix shape:", tfidf_matrix.shape)
    
    return movies_df, ratings_df, tfidf_matrix, tfidf

if __name__ == "__main__":
    movielens_url = "http://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
    
    # Check if the data is already present to avoid re-downloading
    if not os.path.exists("data/ml-latest-small"):
        if not download_and_extract_data(movielens_url):
            exit()
    
    movies, ratings, tfidf_matrix, tfidf_model = load_and_prepare_data()
    
    if movies is not None:
        # Optional: Save processed data to avoid re-running the full preparation
        movies.to_csv("data/processed_movies.csv", index=False)
        ratings.to_csv("data/processed_ratings.csv", index=False)
        print("\nData preparation complete! Processed data saved.")