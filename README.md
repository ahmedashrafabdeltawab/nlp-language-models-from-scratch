# 🧠 NLP & Language Models from Scratch

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-154F5B)
![spaCy](https://img.shields.io/badge/spaCy-09A3D5)

The path from **counting n-grams** to **neural language models**, **multi-head attention** and **sequence-to-sequence** models, with applied NLP projects (sentiment classification, summarization, NER). Each step is implemented by hand to show how modern LLMs are built.

## Learning path

```
n-gram LM ─► char-level LSTM LM ─► word-level LSTM LM ─► multi-head attention ─► seq2seq encoder-decoder
                                                                    (the building blocks of Transformers / LLMs)
```

## Contents

### 1. Statistical language models: `01-statistical-lm/`
| Notebook | What it does |
|---|---|
| [n-gram LM (Reuters / Alice in Wonderland)](01-statistical-lm/ngram_language_model_reuters.ipynb) | Bigram/trigram counts with NLTK, conditional probabilities P(w₃ \| w₁,w₂), random text generation |

### 2. Neural language models: `02-neural-lm/`
| Notebook | What it does |
|---|---|
| [Character-level LSTM](02-neural-lm/char_level_lstm_language_model.ipynb) | Encodes characters as integers / one-hot, trains an LSTM to predict the next character, generates text from a seed |
| [Word-level LSTM (Plato's *Republic*)](02-neural-lm/word_level_lstm_language_model.ipynb) | Cleans and tokenizes the text into 50-token sequences, trains Embedding + LSTM, generates text from a seed |

### 3. Attention & seq2seq: `03-attention-seq2seq/`
| Notebook | What it does |
|---|---|
| [Multi-head attention (PyTorch)](03-attention-seq2seq/multi_head_attention_pytorch.ipynb) | `MultiHeadAttention` module from scratch: Q/K/V projections, scaled dot-product, head splitting/merging, masking |
| [Seq2seq GRU encoder–decoder](03-attention-seq2seq/seq2seq_gru_encoder_decoder.ipynb) | GRU encoder + decoder with teacher forcing in PyTorch |

### 4. Text classification: `04-text-classification/`
| Notebook | Dataset | Reported result |
|---|---|---|
| [Twitter entity sentiment](04-text-classification/twitter_entity_sentiment.ipynb) | Kaggle Twitter Entity Sentiment Analysis (4 classes) | TF-IDF features; Logistic Regression, Naive Bayes, SVM and Random Forest compared (0.68–0.90); best **0.90** test accuracy (n=14,481), **0.946** on the official validation file |
| [Movie-review sentiment](04-text-classification/movie_reviews_sentiment.ipynb) | Kaggle movie reviews | Best accuracy **0.88** (LR / RF / SVM compared) |

### 5. NLP applications: `05-nlp-apps/`
| Notebook | What it does |
|---|---|
| [Extractive summarization (TextRank)](05-nlp-apps/extractive_summarization_glove_textrank.ipynb) | Tennis-articles dataset → sentence cleaning → GloVe-100d sentence vectors → cosine-similarity graph → **PageRank** (networkx) → top-ranked sentences |
| [Summarization app (sumy)](05-nlp-apps/summarization_app_sumy.ipynb) | Streamlit app around sumy's LSA / LexRank summarizers |
| [NER app (spaCy)](05-nlp-apps/named_entity_recognition_app_spacy.ipynb) | Streamlit app highlighting entities with `displacy` |

## Data

`data/` contains public-domain texts used by the language models: *Alice's Adventures in Wonderland* and Plato's *The Republic* (Project Gutenberg). Kaggle datasets (Twitter sentiment, movie reviews, tennis articles) and GloVe embeddings (`glove.6B.100d.txt`) are downloaded separately.

## Run

```bash
pip install -r requirements.txt
python -m nltk.downloader reuters punkt
jupyter lab
```

## Author

**Ahmed Ashraf AbdelTawab**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/ahmed-ashraf-aa00b5304) · [Kaggle](https://www.kaggle.com/ahmedashraf299)

MIT License.
