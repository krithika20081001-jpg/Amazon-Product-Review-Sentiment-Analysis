"""Amazon Product Review Sentiment Analysis - beginner-friendly ML project."""
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_PATH = Path(__file__).parent / "data" / "reviews.csv"

def load_data():
    data = pd.read_csv(DATA_PATH)
    data = data.dropna(subset=["review", "sentiment"])
    data["review"] = data["review"].astype(str).str.strip()
    data["sentiment"] = data["sentiment"].astype(str).str.lower().str.strip()
    data = data[data["sentiment"].isin(["positive", "negative"])]
    return data[data["review"] != ""]

def train_model():
    data = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        data["review"], data["sentiment"], test_size=0.25,
        random_state=42, stratify=data["sentiment"]
    )
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_vec, y_train)
    predictions = model.predict(X_test_vec)

    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=["negative", "positive"]))
    return model, vectorizer

def predict_review(model, vectorizer, review):
    features = vectorizer.transform([review])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    confidence = probabilities[list(model.classes_).index(prediction)]
    return prediction, confidence

def main():
    print("=" * 52)
    print(" AMAZON PRODUCT REVIEW SENTIMENT ANALYSIS")
    print("=" * 52)
    model, vectorizer = train_model()
    print("\nEnter a product review to predict its sentiment.")
    print("Type 'quit' to exit.")
    while True:
        review = input("\nYour review: ").strip()
        if review.lower() == "quit":
            print("Thank you for trying the project!")
            break
        if not review:
            print("Please enter a review.")
            continue
        sentiment, confidence = predict_review(model, vectorizer, review)
        print(f"Predicted sentiment: {sentiment.upper()}")
        print(f"Model confidence: {confidence:.2%}")

if __name__ == "__main__":
    main()
