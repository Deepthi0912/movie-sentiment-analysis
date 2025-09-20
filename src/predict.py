import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sys
import joblib
from src.preprocess import clean_text

def predict(review):
    vectorizer, model = joblib.load("models/sentiment_model.joblib")
    review_clean = clean_text(review)
    X_vec = vectorizer.transform([review_clean])
    prob = model.predict_proba(X_vec)[0]
    label = int(model.predict(X_vec)[0])
    return {"label": label, "prob_negative": float(prob[0]), "prob_positive": float(prob[1])}

if __name__ == "__main__":
    if len(sys.argv) > 1:
        review = sys.argv[1]
        print(predict(review))
    else:
        print("Please provide a review string")
