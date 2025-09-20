import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib
from src.preprocess import clean_text

def main():
    df = pd.read_csv("data/IMDB_Dataset.csv")
    df["review"] = df["review"].apply(clean_text)

    X = df["review"]
    y = df["sentiment"].map({"positive": 1, "negative": 0})

    vectorizer = TfidfVectorizer(max_features=5000)
    X_vec = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    print("Train accuracy:", model.score(X_train, y_train))
    print("Test accuracy:", model.score(X_test, y_test))

    joblib.dump((vectorizer, model), "models/sentiment_model.joblib")

if __name__ == "__main__":
    main()
