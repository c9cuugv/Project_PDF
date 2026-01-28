# Invoice Similarity Comparison Tool

This project provides a robust system to automatically categorize and find the most similar invoice from a database of existing invoices using TF-IDF and Cosine Similarity.

## Features

- **PDF Text Extraction**: Extracts text from PDF invoices using `fitz` (PyMuPDF).
- **Intelligent Preprocessing**: Cleans and tokenizes text, removing punctuation, numbers, and stopwords using `nltk`.
- **TF-IDF Vectorization**: Converts text into numerical vectors.
- **Cosine Similarity**: Finds the best match from a database of invoices.
- **CLI Interface**: Easy-to-use Command Line Interface for training and matching.
- **Model Persistence**: Save and load trained models to avoid retraining every time.
- **Automated Scanning**: Automatically processes all PDFs in a given directory.

## Requirements

- Python 3.x
- `click`
- `fitz` (PyMuPDF)
- `nltk`
- `scikit-learn`
- `joblib`
- `tqdm`
- `numpy`

## Installation

1. Clone the repository.
2. Install the required packages:

```bash
pip install -r requirements.txt
```

3. The script will automatically download necessary NLTK data (punkt, stopwords) on the first run.

## Usage

The tool is run via the command line using `Matching_PDF.py`. It has two main commands: `train` and `match`.

### 1. Training a Model

You can train a model on a directory of existing PDF invoices and optionally save it for later use.

```bash
# Train on a folder and save the model
python Matching_PDF.py train --data-dir ./my_invoices --save-model invoice_model.pkl

# Train without saving (useful for quick checks, but mostly you'd use 'match' for that)
python Matching_PDF.py train --data-dir ./my_invoices
```

### 2. Matching an Invoice

Find the most similar invoice to a new input PDF.

**Option A: Using a saved model (Fast)**

```bash
python Matching_PDF.py match --input new_invoice.pdf --model invoice_model.pkl
```

**Option B: Training on the fly (Slower)**

If you don't have a saved model, you can provide the data directory directly. The tool will train on the data and then match.

```bash
python Matching_PDF.py match --input new_invoice.pdf --data-dir ./my_invoices
```

## How It Works

1. **Extraction**: The tool reads text from each page of the PDF.
2. **Preprocessing**: Converts text to lowercase, removes non-alphabetic characters, and filters out common English stopwords.
3. **Vectorization**: Uses TF-IDF (Term Frequency-Inverse Document Frequency) to represent documents as vectors.
4. **Comparison**: Calculates the Cosine Similarity between the input vector and all database vectors. The highest score indicates the best match.

## License

This project is open-source and available under the MIT License.
