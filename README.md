# Spam Detection and Text Analysis

Portfolio project focused on spam email classification and exploratory NLP analysis on an email dataset.

The repository contains a notebook that:

- explores and cleans an email dataset
- trains a neural network for spam detection
- identifies the dominant topics in spam emails with LDA topic modeling
- measures semantic similarity between discovered spam topics
- extracts organization entities from email text with spaCy NER

## Repository Structure

```text
.
|-- data/
|   `-- spam_dataset.csv
|-- Spam Detection_portfolio.ipynb
|-- requirements.txt
`-- .gitignore
```

## Dataset

The notebook uses `data/spam_dataset.csv`, which is already included in the repository.

Expected columns used in the analysis:

- `text`: email content
- `label`: textual class label
- `label_num`: numeric class label

## Main Workflow

1. Load the dataset and inspect balance, missing values, and duplicates.
2. Clean the email text through lowercasing, punctuation removal, lemmatization, stopword removal, and digit removal.
3. Vectorize the cleaned text with `CountVectorizer`.
4. Rebalance the classes with `SMOTE`.
5. Train a TensorFlow/Keras neural network for binary spam detection.
6. Filter spam emails and apply LDA topic modeling to identify the main spam themes.
7. Use pretrained GloVe embeddings to compare topic similarity.
8. Run spaCy Named Entity Recognition to extract organization names from emails.

## Results Summary

- The notebook reports about 99% accuracy on the spam classification task.
- The LDA analysis groups spam emails into three broad themes:
  - software
  - male performance enhancement
  - finance and investments
- A final NER section extracts organization entities from the email corpus.

## Requirements

The project relies on the libraries listed in `requirements.txt`.

After creating and activating a virtual environment, install the dependencies:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The notebook also downloads the NLTK stopwords corpus at runtime.

## How To Run

```bash
jupyter notebook
```

Then open `Spam Detection_portfolio.ipynb` and run the cells in order.

Note: the semantic similarity section downloads the pretrained `glove-wiki-gigaword-300` embeddings through `gensim.downloader`, so the first run may take additional time and requires an internet connection.

