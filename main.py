# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load Dataset
movies = pd.read_csv(r"E:\Internships\Syntecxhub\Task_4_Movie Recommendation System\dataset\movies.csv")
ratings = pd.read_csv(r"E:\Internships\Syntecxhub\Task_4_Movie Recommendation System\dataset\ratings.csv")

# EDA
print("Movies Shape:", movies.shape)
print("Ratings Shape:", ratings.shape)

print("\nMovies Info")
print(movies.info())

print("\nRatings Info")
print(ratings.info())

print("\nMissing Values")
print(movies.isnull().sum())
print(ratings.isnull().sum())

print("\nDuplicate Rows")
print(movies.duplicated().sum())
print(ratings.duplicated().sum())

print("\nRatings Statistics")
print(ratings.describe())

# Top Genres
genres = movies["genres"].str.split("|").explode()

plt.figure(figsize=(12,6))
genres.value_counts().head(10).plot(kind="bar")
plt.title("Top 10 Movie Genres")
plt.xlabel("Genre")
plt.ylabel("Count")
plt.show()

# Ratings Distribution
plt.figure(figsize=(8,5))
sns.histplot(ratings["rating"], bins=10)
plt.title("Ratings Distribution")
plt.show()

# Data Cleaning
movies = movies.drop_duplicates()
movies = movies.fillna("")

# Feature Engineering
movies["content"] = (
    movies["title"] + " " +
    movies["genres"]
)

# TF-IDF
tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(movies["content"])

# Cosine Similarity
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Recommendation Function
indices = pd.Series(movies.index, index=movies["title"]).drop_duplicates()

def recommend(movie_title, num_recommendations=5):

    if movie_title not in indices:
        return "Movie not found."

    idx = indices[movie_title]

    sim_scores = list(enumerate(cosine_sim[idx]))

    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    sim_scores = sim_scores[1:num_recommendations+1]

    movie_indices = [i[0] for i in sim_scores]

    return movies[["title","genres"]].iloc[movie_indices]

# Test
print(recommend("Toy Story (1995)"))

print(recommend("Jumanji (1995)"))

print(recommend("Batman Begins (2005)"))