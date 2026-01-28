import os
import re
import fitz  # PyMuPDF
import nltk
import click
import joblib
import numpy as np
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# Ensure NLTK data is available
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('tokenizers/punkt_tab')
except (LookupError, OSError):
    print("Downloading NLTK resources...")
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('punkt_tab')

class PDFProcessor:
    """Handles PDF text extraction and preprocessing."""

    STOP_WORDS = set(stopwords.words('english'))

    @staticmethod
    def extract_text(file_path: str) -> str:
        """Extracts text from a PDF file."""
        text = ""
        try:
            with fitz.open(file_path) as doc:
                for page in doc:
                    text += page.get_text()
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            return ""
        return text

    @staticmethod
    def preprocess_text(text: str) -> str:
        """Cleans and tokenizes text."""
        text = text.lower()
        text = re.sub(r'[\W\d]', ' ', text)  # Remove non-word characters and digits
        tokens = word_tokenize(text)
        # Remove stopwords
        tokens = [word for word in tokens if word not in PDFProcessor.STOP_WORDS]
        return ' '.join(tokens)

class InvoiceMatcher:
    """Manages training and matching of invoices."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = None
        self.filenames = []
        self.is_trained = False

    def train(self, data_dir: str):
        """Trains the model on PDFs in the specified directory."""
        if not os.path.isdir(data_dir):
            raise FileNotFoundError(f"Directory not found: {data_dir}")

        pdf_files = [f for f in os.listdir(data_dir) if f.lower().endswith('.pdf')]
        if not pdf_files:
            raise ValueError(f"No PDF files found in {data_dir}")

        documents = []
        self.filenames = []

        print(f"Processing {len(pdf_files)} files from {data_dir}...")
        for filename in tqdm(pdf_files, desc="Reading PDFs"):
            filepath = os.path.join(data_dir, filename)
            text = PDFProcessor.extract_text(filepath)
            if text.strip():
                processed_text = PDFProcessor.preprocess_text(text)
                documents.append(processed_text)
                self.filenames.append(filepath)
            else:
                print(f"Warning: No text found in {filename}")

        if not documents:
            raise ValueError("No valid text extracted from PDFs.")

        print("Vectorizing text...")
        self.tfidf_matrix = self.vectorizer.fit_transform(documents)
        self.is_trained = True
        print("Training complete.")

    def match(self, input_file: str):
        """Finds the most similar invoice to the input file."""
        if not self.is_trained:
            raise RuntimeError("Model is not trained. Load a model or train on a directory first.")

        if not os.path.isfile(input_file):
            raise FileNotFoundError(f"File not found: {input_file}")

        text = PDFProcessor.extract_text(input_file)
        if not text.strip():
            raise ValueError("Input PDF contains no extractable text.")

        processed_text = PDFProcessor.preprocess_text(text)
        input_vector = self.vectorizer.transform([processed_text])

        similarities = cosine_similarity(input_vector, self.tfidf_matrix).flatten()

        best_match_idx = similarities.argmax()
        best_match_score = similarities[best_match_idx]
        best_match_filename = self.filenames[best_match_idx]

        return best_match_filename, best_match_score

    def save(self, filepath: str):
        """Saves the trained model to a file."""
        if not self.is_trained:
            raise RuntimeError("Cannot save an untrained model.")
        joblib.dump(self, filepath)
        print(f"Model saved to {filepath}")

    @staticmethod
    def load(filepath: str) -> 'InvoiceMatcher':
        """Loads a trained model from a file."""
        if not os.path.isfile(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        return joblib.load(filepath)

@click.group()
def cli():
    """Invoice Similarity Matching Tool"""
    pass

@cli.command()
@click.option('--data-dir', required=True, type=click.Path(exists=True), help='Directory containing invoice PDFs.')
@click.option('--save-model', type=click.Path(), help='Path to save the trained model (e.g., model.pkl).')
def train(data_dir, save_model):
    """Train the model on a directory of PDFs."""
    matcher = InvoiceMatcher()
    try:
        matcher.train(data_dir)
        if save_model:
            matcher.save(save_model)
    except Exception as e:
        print(f"Error: {e}")

@cli.command()
@click.option('--input', 'input_file', required=True, type=click.Path(exists=True), help='Path to the input PDF invoice.')
@click.option('--model', type=click.Path(exists=True), help='Path to a saved model file.')
@click.option('--data-dir', type=click.Path(exists=True), help='Directory of invoices to train on temporarily (if no model provided).')
def match(input_file, model, data_dir):
    """Find the most similar invoice."""
    matcher = None
    
    if model:
        try:
            matcher = InvoiceMatcher.load(model)
        except Exception as e:
            print(f"Error loading model: {e}")
            return
    elif data_dir:
        matcher = InvoiceMatcher()
        try:
            matcher.train(data_dir)
        except Exception as e:
            print(f"Error during temporary training: {e}")
            return
    else:
        print("Error: You must provide either --model or --data-dir.")
        return

    try:
        match_file, score = matcher.match(input_file)
        print("\n--- Match Result ---")
        print(f"Most similar invoice: {match_file}")
        print(f"Similarity Score: {score:.4f}")

        if score < 0.1:
            print("Warning: Low similarity score. Matches might not be accurate.")

    except Exception as e:
        print(f"Error matching invoice: {e}")

if __name__ == '__main__':
    cli()
