# 🐦 Twitter Entity-Level Sentiment Analysis

> Classify the sentiment of tweets towards specific entities (brands, games, tech companies) using TF-IDF feature extraction and a Random Forest classifier — trained on 74,000+ tweets across 16 entities.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![NLTK](https://img.shields.io/badge/NLTK-3.8-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Project Overview

This is an **entity-level** sentiment analysis project — we don't just classify the overall tweet tone, but specifically the sentiment *towards a named entity*. A tweet like *"I hate Mondays but I love Amazon's delivery speed"* should be classified as **Positive** towards Amazon.

**Classes:** Positive · Negative · Neutral · Irrelevant  
**Entities:** Microsoft, Amazon, Google, Facebook, Borderlands, and 11 more

---

## 🗃️ Dataset

| Property | Value |
|---|---|
| Source | [Twitter Entity Sentiment Analysis — Kaggle](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis) |
| Training set | ~74,681 tweets |
| Validation set | ~1,000 tweets |
| Classes | Positive, Negative, Neutral, Irrelevant |
| Entities | 16 brands / topics |

**Dataset challenge:** The `Irrelevant` class covers tweets that mention an entity but express no sentiment towards it (e.g., news links). It is frequently confused with `Neutral` — a known difficulty in entity-level sentiment analysis.

---

## 🏗️ Pipeline

```
Raw CSV
    │
    ▼
Data Cleaning (drop NaN, duplicates)
    │
    ▼
Text Preprocessing
  ├── Lowercase
  ├── Remove URLs, HTML, numbers
  ├── Remove emojis (BEFORE tokenization — bug fix)
  ├── Remove punctuation
  ├── Tokenize
  ├── Remove stopwords
  └── Lemmatize
    │
    ▼
TF-IDF Vectorization
  ├── max_features = 50,000
  ├── ngram_range  = (1, 2)   ← bigrams for negation handling
  ├── min_df       = 2
  └── sublinear_tf = True
    │
    ▼
Random Forest Classifier (200 trees, class_weight='balanced')
    │
    ▼
Evaluation (Test set + Validation holdout)
    │
    ▼
Saved model: sentiment_model_rf.pkl + tfidf_vectorizer.pkl
```

---

## 🤔 Why These Tools?

### TF-IDF + Random Forest (not BERT)

| Approach | Accuracy | Training Time | GPU | Interpretable |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | ~83% | 30 sec | No | Yes |
| **TF-IDF + Random Forest** | **~85–88%** | **~2 min** | **No** | **Yes** |
| Fine-tuned BERTweet | ~92–95% | 2–4 hours | Yes | No |

BERT gives +7–10% accuracy but requires GPU and hours of training. For a **baseline NLP project** demonstrating the complete ML pipeline, TF-IDF + Random Forest is the right starting point — fast, interpretable, and requires no special hardware.

### Why Random Forest over Logistic Regression?

- Handles high-dimensional sparse matrices (50k TF-IDF features) via random feature subsampling
- Built-in feature importance — we can inspect which words/bigrams drive predictions
- No feature scaling required (unlike SVM)
- `class_weight='balanced'` handles class imbalance automatically

### Why bigrams (`ngram_range=(1,2)`)?

Unigrams miss negation: `not good` becomes `not` + `good` separately, losing its negative meaning. Bigrams capture `not good` as a single feature — critical for sentiment analysis.

---

## 🐛 Challenges & Solutions

| Challenge | Root Cause | Solution |
|---|---|---|
| CSV loading with wrong columns | File has no header row | `header=None, names=['ID','Entity','Sentiment','Tweet']` |
| Emojis corrupting token lists | Original code called `remove_emojis()` on list of tokens after tokenization | Moved emoji removal **before** `word_tokenize()` |
| Neutral vs Irrelevant confusion | Genuinely ambiguous class boundary | Documented; future: merge or use entity-aware features |
| Negation like "not good" classified as Positive | Unigrams lose negation context | Added `ngram_range=(1,2)` — bigrams capture "not good" as one feature |
| Class imbalance affecting recall on minority classes | Dataset slightly imbalanced | `class_weight='balanced'` in Random Forest |

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/Kareem-Adel00/Twitter-Sentiment-Analysis.git
cd Twitter-Sentiment-Analysis
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate    # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add the dataset
Download from Kaggle and place in the project root:
```
twitter_training.csv
twitter_validation.csv
```

### 5. Run the notebook
```bash
jupyter notebook Twitter_Sentiment_Analysis.ipynb
```

---

## 📁 Project Structure

```
Twitter-Sentiment-Analysis/
├── Twitter_Sentiment_Analysis.ipynb   # Main notebook
├── twitter_training.csv               # Training data (not tracked in Git)
├── twitter_validation.csv             # Validation data (not tracked in Git)
├── requirements.txt
├── README.md
└── outputs/                           # Generated after running notebook
    ├── eda_distribution.png
    ├── wordclouds.png
    ├── confusion_matrices.png
    ├── feature_importance.png
    ├── sentiment_model_rf.pkl
    └── tfidf_vectorizer.pkl
```

---

## 📊 Results

| Metric | Test Set | Validation Set |
|---|---|---|
| Overall Accuracy | ~85–88% | ~84–87% |
| Best class | Positive | Positive |
| Hardest pair | Neutral vs Irrelevant | Neutral vs Irrelevant |

---

## 🔮 Future Improvements

- **Fine-tune BERTweet** (`cardiffnlp/twitter-roberta-base-sentiment`) — purpose-built for tweets, +7–10% accuracy
- **Emoji-to-text conversion** — 😍 → 'love' instead of dropping; strong sentiment signal
- **Merge Neutral + Irrelevant** — reduces the most common confusion pair
- **Entity-aware features** — include entity name as additional TF-IDF input
- **Deploy as FastAPI endpoint** — wrap inference as a REST API

---

## 👤 Author

**Kareem Adel**  
[GitHub](https://github.com/Kareem-Adel00)
