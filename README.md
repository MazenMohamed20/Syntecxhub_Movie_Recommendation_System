# 🎬 Movie Recommendation System

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge\&logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?style=for-the-badge\&logo=scikit-learn)
![TF-IDF](https://img.shields.io/badge/TF--IDF-Vectorization-blueviolet?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Complete-success?style=for-the-badge)

> A **Content-Based Movie Recommendation System** built using **TF-IDF Vectorization** and **Cosine Similarity** on the MovieLens dataset.
> Developed as part of the **SyntecxHub Machine Learning Track — Week 4 Project**.

---

## 📌 Project Overview

This project builds a movie recommendation engine that suggests similar movies based on their titles and genres using Natural Language Processing (NLP) techniques.

| Metric                  | Value                   |
| ----------------------- | ----------------------- |
| **Recommendation Type** | Content-Based Filtering |
| **Feature Extraction**  | TF-IDF Vectorization    |
| **Similarity Measure**  | Cosine Similarity       |
| **Dataset**             | MovieLens Latest Small  |
| **Movies**              | 9,742                   |
| **Ratings**             | 100,836                 |

---

## 📂 Project Structure

```text
Movie-Recommendation-System/
│
├── dataset/
│   ├── movies.csv
│   ├── ratings.csv
│   ├── links.csv
│   └── tags.csv
│
├── main.py                  # Build recommendation engine
├── predict.py               # Test recommendations
├── requirements.txt
└── README.md
```

---

## 🔄 Pipeline

```text
Load Dataset → EDA → Data Cleaning → Feature Engineering
      → TF-IDF Vectorization → Cosine Similarity
      → Recommendation Engine → Movie Recommendations
```

### Step-by-step

### **1. Load Dataset**

```python
movies = pd.read_csv("dataset/movies.csv")
ratings = pd.read_csv("dataset/ratings.csv")
```

---

### **2. Exploratory Data Analysis (EDA)**

```python
print(movies.shape)
print(ratings.shape)

movies.isnull().sum()
ratings.isnull().sum()
```

---

### **3. Data Cleaning**

```python
movies = movies.drop_duplicates()
movies = movies.fillna("")
```

---

### **4. Feature Engineering**

```python
movies["content"] = movies["title"] + " " + movies["genres"]
```

---

### **5. TF-IDF Vectorization**

```python
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["content"])
```

---

### **6. Cosine Similarity**

```python
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
```

---

### **7. Recommendation Function**

```python
recommend("Toy Story (1995)")
```

---

## 📊 Sample Results

**Input**

```text
Toy Story (1995)
```

**Recommended Movies**

```text
Toy Story 2 (1999)
A Bug's Life (1998)
Monsters, Inc. (2001)
Finding Nemo (2003)
Cars (2006)
```

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Syntecxhub_Movie_Recommendation_System.git
cd Syntecxhub_Movie_Recommendation_System
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Build the recommendation engine

```bash
python main.py
```

### 4. Test movie recommendations

```bash
python predict.py
```

---

## 🧰 Tech Stack

* **Python 3.11**
* **Pandas**
* **NumPy**
* **Matplotlib**
* **Seaborn**
* **Scikit-Learn**
* **TF-IDF Vectorizer**
* **Cosine Similarity**

---

## 📈 Key Insights

* Built a **Content-Based Recommendation System** using movie metadata.
* Combined movie titles and genres to create meaningful text features.
* Used **TF-IDF Vectorization** to convert text into numerical vectors.
* Applied **Cosine Similarity** to measure similarity between movies.
* Successfully generated personalized movie recommendations with a lightweight and efficient approach.

---

## 🔮 Future Improvements

* Add movie posters using the TMDB API.
* Build an interactive Streamlit web application.
* Implement Collaborative Filtering.
* Develop a Hybrid Recommendation System.
* Add user-based personalized recommendations.

---

## 👤 Author

**Mazen Mohamed**
Machine Learning Trainee — SyntecxHub

[![GitHub](https://img.shields.io/badge/GitHub-Profile-black?style=flat\&logo=github)](https://github.com/MazenMohamed20)

---

## 📜 License

This project is open source and available under the **MIT License**.
