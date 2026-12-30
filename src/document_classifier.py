
import json
import re
import unicodedata
from pathlib import Path

import numpy as np


class DocumentClassifier:

    def __init__(self):
        project_dir = Path(__file__).resolve().parent.parent
        model_dir = project_dir / "models"

        # Support both possible file locations
        if (model_dir / "vocabulary.json").exists():
            inference_dir = model_dir
        else:
            inference_dir = model_dir / "local_inference"

        vocabulary_path = inference_dir / "vocabulary.json"
        parameters_path = inference_dir / "model_parameters.npz"

        if not vocabulary_path.exists():
            raise FileNotFoundError(f"Missing: {vocabulary_path}")

        if not parameters_path.exists():
            raise FileNotFoundError(f"Missing: {parameters_path}")

        with open(vocabulary_path, "r", encoding="utf-8") as file:
            self.vocabulary = json.load(file)

        self.vocabulary = {
            word: int(index)
            for word, index in self.vocabulary.items()
        }

        parameters = np.load(parameters_path, allow_pickle=True)

        self.idf = parameters["idf"]
        self.coefficients = parameters["coefficients"]
        self.intercept = parameters["intercept"]
        self.classes = parameters["classes"]

        # Check that the exported model dimensions agree
        if self.coefficients.shape[1] != len(self.vocabulary):
            raise ValueError("Vocabulary and coefficient dimensions do not match.")

        if self.idf.shape[0] != len(self.vocabulary):
            raise ValueError("Vocabulary and IDF dimensions do not match.")

        if self.coefficients.shape[0] != len(self.classes):
            raise ValueError("Class and coefficient dimensions do not match.")

    def preprocess_tokens(self, text):
        # Match TfidfVectorizer's Unicode accent stripping and lowercase
        text = unicodedata.normalize("NFKD", str(text))
        text = "".join(
            char for char in text
            if not unicodedata.combining(char)
        )
        text = text.lower()

        # Match sklearn's default token pattern:
        # (?u)\b\w\w+\b
        tokens = re.findall(r"\b\w\w+\b", text)

        return tokens

    def vectorize(self, text):
        tokens = self.preprocess_tokens(text)

        vector = np.zeros(len(self.vocabulary), dtype=np.float64)

        # Count unigram features
        for token in tokens:
            index = self.vocabulary.get(token)

            if index is not None:
                vector[index] += 1

        # Count adjacent bigram features
        for i in range(len(tokens) - 1):
            bigram = tokens[i] + " " + tokens[i + 1]
            index = self.vocabulary.get(bigram)

            if index is not None:
                vector[index] += 1

        # Apply sublinear term frequency
        nonzero = vector > 0
        vector[nonzero] = 1.0 + np.log(vector[nonzero])

        # Apply IDF
        vector *= self.idf

        # L2 normalization
        norm = np.linalg.norm(vector)

        if norm > 0:
            vector /= norm

        return vector

    def predict_proba(self, text):
        vector = self.vectorize(text)

        scores = (
            self.coefficients @ vector
            + self.intercept
        )

        # Numerically stable softmax
        scores -= np.max(scores)
        probabilities = np.exp(scores)
        probabilities /= np.sum(probabilities)

        return probabilities

    def predict(self, text):
        probabilities = self.predict_proba(text)
        predicted_index = np.argmax(probabilities)

        return str(self.classes[predicted_index])

    def predict_document(self, text):
        probabilities = self.predict_proba(text)
        predicted_index = np.argmax(probabilities)

        return {
            "document_type": str(self.classes[predicted_index]),
            "confidence": float(probabilities[predicted_index]),
            "probabilities": {
                str(label): float(probability)
                for label, probability in zip(
                    self.classes, probabilities
                )
            }
        }


# Load the trained model once when this module is imported
classifier = DocumentClassifier()


def predict_document(text):
    return classifier.predict_document(text)

