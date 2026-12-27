# Phishing Email Detection Model

A Scikit-learn machine learning project that trains on a labeled dataset of phishing and legitimate emails, extracts textual and URL-based security features, classifies emails as **Phishing** or **Safe**, and reports model accuracy, confusion matrix, and precision/recall metrics.

Inspired by the [Phishing Email Detection Code using Machine Learning in Python](https://www.youtube.com/watch?v=5qica9DYTGY) tutorial (Asim Code) and extended with custom URL/keyword feature extraction, a labeled CSV dataset, confusion matrix display, model persistence, and interactive classification.

## Key Features

- **Labeled Email Dataset (`data/emails.csv`)** — Includes 60 balanced synthetic phishing (`1`) and legitimate/safe (`0`) email examples for training and evaluation.
- **Hybrid Feature Extraction (`features.py`)**
  - **Textual NLP Features:** `TfidfVectorizer` with unigrams and bigrams (`ngram_range=(1, 2)`) and English stop-word removal.
  - **URL & Security Signals:** Custom Scikit-learn transformer (`EmailFeatureExtractor`) capturing URL count, IP-based links, suspicious TLDs, urgent/phishing keyword count, exclamation marks, uppercase ratio, and digit ratio.
- **Machine Learning Classification (`model.py`)** — Combines both feature streams via `FeatureUnion` and trains a `MultinomialNB` (Naive Bayes) classifier on a stratified 80/20 train-test split.
- **Model Evaluation Metrics** — Displays overall **Accuracy**, a labeled 2×2 **Confusion Matrix**, and a full **Classification Report** (Precision, Recall, F1-score).
- **Interactive Prediction CLI (`main.py`)** — Classifies any user-entered email as **Phishing** or **Safe** with confidence probabilities and a breakdown of detected links and keywords.

## Project Structure

```text
Phishing Email Detection Model/
├── data/
│   └── emails.csv        # Labeled training/testing dataset (text, label)
├── features.py           # URL, keyword, and stylistic feature extractor
├── model.py              # Scikit-learn Pipeline training, evaluation, and prediction
├── main.py               # Interactive CLI displaying metrics and live predictions
├── test_detector.py      # Unit tests for feature extraction and classification
├── requirements.txt      # Python dependencies (scikit-learn, pandas, numpy, joblib)
├── .gitignore            # Excludes __pycache__ and saved *.joblib models
└── README.md             # Project documentation
```

## Getting Started

### Prerequisites

- **Python 3.10+**

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Training, Evaluation & Interactive Classifier

```bash
python main.py
```

### Run Unit Tests

```bash
python -m unittest test_detector.py -v
```

## Example Output

```text
=== Phishing Email Detection Model (Scikit-learn) ===

Dataset loaded: 60 emails (Train: 48, Test: 12)
Model Accuracy: 100.00%

--- Confusion Matrix ---
                  Predicted Safe   Predicted Phishing
Actual Safe       6                0
Actual Phishing   0                6

Email text: URGENT: Verify your password immediately at 192.0.2.50/verify

--- Prediction Result ---
Classification:       Phishing
Confidence:           98.42%
Phishing Probability: 98.42%
Safe Probability:     1.58%

--- Extracted Email Features ---
URLs Detected (1):   ['192.0.2.50/verify']
IP-Based URL:         Yes
Suspicious TLD:       No
Urgent Keywords (4): urgent, immediately, verify, password
Exclamation Marks:    0
Uppercase Ratio:      19.2%
```

## Extending the Dataset

To train on a larger real-world dataset (such as a Kaggle phishing email CSV), replace `data/emails.csv` with any CSV containing `text` and `label` (`0` for Safe, `1` for Phishing) columns and re-run `python main.py`.
