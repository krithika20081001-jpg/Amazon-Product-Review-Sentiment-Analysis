# Amazon Product Review Sentiment Analysis

A beginner-friendly Machine Learning project that classifies product reviews as **positive** or **negative** using Python, TF-IDF text features, and Logistic Regression.

## Features
- Loads and cleans review text from a CSV file.
- Converts text into numerical features using TF-IDF.
- Splits the dataset into training and testing sets.
- Trains a Logistic Regression classifier.
- Evaluates the model using accuracy, precision, recall, F1-score, and a confusion matrix.
- Accepts a new review from the user and predicts its sentiment with a confidence score.

## Technologies
- Python
- Pandas
- Scikit-learn
- TF-IDF
- Logistic Regression

## Project structure
```
Amazon-Product-Review-Sentiment-Analysis/
├── data/
│   └── reviews.csv
├── main.py
├── requirements.txt
└── README.md
```

## Run locally
1. Clone or download this repository.
2. Open the project folder in VS Code.
3. (Recommended) Create and activate a virtual environment.
4. Install the required libraries:

```bash
pip install -r requirements.txt
```

5. Run the application:

```bash
python main.py
```

Enter a review when prompted. Type `quit` to exit.

## Dataset note
The included CSV contains a small, manually prepared sample dataset for learning and demonstration. It is **not** a large or official Amazon dataset. Model metrics from this small dataset are for demonstration only and should not be treated as real-world performance. For a stronger model, train and evaluate it on a larger, properly labelled review dataset.

## How it works
1. Text cleaning removes empty or invalid rows.
2. TF-IDF represents words and word pairs as numerical features.
3. The dataset is split into training and testing portions.
4. Logistic Regression learns to distinguish positive and negative reviews.
5. The trained model predicts the sentiment of a new review.

## Future improvements
- Use a larger real-world labelled dataset.
- Add advanced text preprocessing and cross-validation.
- Build a Streamlit web interface.
- Compare Logistic Regression with Naive Bayes and other classifiers.

---
Created as a learning project to practise Natural Language Processing and Machine Learning.
