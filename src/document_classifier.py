
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


# STEP 1: Load the training dataset
data = pd.read_csv("../training_data/training_documents.csv")

X = data["text"]
y = data["label"]


# STEP 2: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# STEP 3: Create the ML pipeline
model = Pipeline([

    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        stop_words="english"
    )),

    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))

])


# STEP 4: Train the model
model.fit(X_train, y_train)


# STEP 5: Evaluate the model
predictions = model.predict(X_test)

print("Classification Report:")
print(classification_report(y_test, predictions))


# STEP 6: Save the trained model
joblib.dump(model, "document_classifier.pkl")

print("Model saved successfully!")


# STEP 7: Test with a new document
new_document = """
TAX INVOICE
Invoice Number: ABC2026-105
Subtotal: 15000
GST: 2700
Grand Total: 17700
"""

prediction = model.predict([new_document])

probabilities = model.predict_proba([new_document])[0]

print("\nPredicted document type:", prediction[0])

print("\nClass probability estimates:")

for category, probability in zip(
    model.classes_, probabilities
):
    print(category, ":", round(probability * 100, 2), "%")
