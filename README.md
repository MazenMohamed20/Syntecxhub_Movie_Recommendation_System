<p align="center">
  <img src="https://raw.githubusercontent.com/MazenMohamed20/MazenMohamed20/main/assets/31-repo-movie-recs.png" alt="movie-recs" width="100%">
</p>

# Movie Recommendation System

A content-based movie recommender: pick a title and get the five most similar movies by title and genre.

This is a small NLP exercise from the SyntecxHub machine learning track (Week 4), built on the MovieLens small dataset. It is a learning project.

## How it works

1. Load `movies.csv` (9,742 movies) and `ratings.csv`.
2. Build one text field per movie: title + genres.
3. Turn it into TF-IDF vectors (English stop words removed).
4. Compute pairwise cosine similarity.
5. `recommend(title, n=5)` returns the `n` movies with the highest similarity to the one you gave.

The script also draws two exploratory charts (top 10 genres, ratings distribution), saved in the repo as `top 10 movie genres.png` and `ratings distribution.png`.

## Example output

Real output from running the recommender on the included data:

```
Toy Story (1995)  ->  Toy Story 2 (1999)
                      Toy Story 3 (2010)
                      Toy, The (1982)
                      We're Back! A Dinosaur's Story (1993)
                      Now and Then (1995)

Jumanji (1995)    ->  Jumanji: Welcome to the Jungle (2017)
                      Now and Then (1995)
                      Toy Story (1995)
                      Gordy (1995)
                      Tall Tale (1995)
```

The first few results are sensible (sequels first). Further down the list shows the limit of the approach: similarity is driven by shared title words and genre tags, so unrelated movies with matching genres, or a shared word like "Toy", can appear.

## Limitations

- Content-based only. It uses the title and genre text, and ignores plot, cast, tags and the 100,836 ratings (ratings are loaded for the charts, not for recommending).
- No evaluation of recommendation quality.
- Titles must be typed exactly as in the dataset, including the year, for example `Toy Story (1995)`.
- `main.py` reads the CSV files through absolute Windows paths from the author's machine.

## Stack

Python, pandas, NumPy, scikit-learn (TF-IDF, cosine similarity), matplotlib, seaborn.

## Repository layout

```
main.py               loads data, draws charts, builds the similarity matrix, defines recommend()
predict.py            asks for a title and prints recommendations
movies.csv            MovieLens movies
ratings.csv           MovieLens ratings
requirements.txt
```

## Run it locally

```bash
git clone https://github.com/MazenMohamed20/Syntecxhub_Movie_Recommendation_System.git
cd Syntecxhub_Movie_Recommendation_System
pip install -r requirements.txt
```

In `main.py`, replace the two `E:\Internships\...` paths with `movies.csv` and `ratings.csv`. Then:

```bash
python predict.py
```

`predict.py` imports `main.py`, so it also runs the charts first.

## Author

Mazen Mohamed Fayez, [@MazenMohamed20](https://github.com/MazenMohamed20)


