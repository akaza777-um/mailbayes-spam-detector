# MailBayes — Naive Bayes & N-Gram Spam Email Detector

A full-stack machine learning web application for real-time spam email classification powered by a **Multinomial Naive Bayes** classifier and configurable **N-gram** feature extraction, paired with a modern **React + TypeScript + Vite** frontend.

## Features

- **Real-Time Email Classifier**: Score single emails or batch lists with calibrated spam/ham probabilities, log-odds scores, and Bayes breakdown (`log P(c)`, `log P(d | spam)`, `log P(d | ham)`).
- **Evidence Highlighting & Signal Chart**: Inspect exact tokens highlighted by their log-odds contribution plus a diverging bar chart of top spam/ham n-grams.
- **N-Gram & Smoothing Lab**: Tune n-gram ranges (`1–1`, `2–2`, `3–3`, `1–2`, `1–3`), Laplace smoothing (`α`), stopword removal, token normalization (`<url>`, `<email>`, `<money>`, `<percent>`, `<num>`), minimum document frequency, and stratified train/test split — then retrain live.
- **Side-by-Side N-Gram Benchmark**: Compare Unigrams, Bigrams, Trigrams, Uni+Bi, and Uni+Bi+Tri on the exact same stratified split.
- **Model Metrics & Diagnostics**: Accuracy, Precision, Recall, F1 Score, ROC AUC, interactive Confusion Matrix, SVG ROC Curve, and misclassified test examples.
- **Interactive Corpus Management**: Browse/filter the labeled dataset and append new spam or ham emails that immediately retrain the model.

## Architecture

```
spam-shield-nb/
├── backend/
│   ├── data/
│   │   └── emails.csv          # Labeled email corpus (spam & ham)
│   ├── naive_bayes.py          # Multinomial NB + N-gram engine (zero dependencies)
│   ├── server.py               # ThreadingHTTPServer JSON API (+ static SPA fallback)
│   └── test_model.py           # Unit tests for tokenizer, n-grams, NB & metrics
└── frontend/
    ├── src/
    │   ├── components/         # Classifier, N-Gram Lab, Metrics, Dataset, SVG Charts
    │   ├── lib/api.ts          # Typed REST client
    │   ├── types/api.ts        # Strict TypeScript interfaces
    │   ├── App.tsx
    │   └── styles.css
    ├── index.html
    ├── package.json
    ├── tsconfig.json
    └── vite.config.ts
```

## How the Math Works

In log space, Multinomial Naive Bayes computes a score for each class $c \in \{\text{spam}, \text{ham}\}$:

$$\text{score}(c \mid d) = \log P(c) + \sum_{g \in d} \text{count}(g, d) \cdot \log P(g \mid c)$$

With **Laplace (Lidstone) smoothing** $\alpha$ over vocabulary $V$:

$$P(g \mid c) = \frac{\text{count}(g, c) + \alpha}{\sum_{g' \in V} \text{count}(g', c) + \alpha \cdot |V|}$$

And converts the log-odds score into a probability via the logistic sigmoid:

$$P(\text{spam} \mid d) = \sigma\bigl(\text{score}(\text{spam} \mid d) - \text{score}(\text{ham} \mid d)\bigr)$$

## Running Locally

### 1. Start the Python ML Backend

Zero external pip dependencies are required — Python 3.9+ standard library only:

```bash
cd backend
python server.py
```

The API listens on `http://127.0.0.1:8000`.

### 2. Start the TypeScript Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173` in your browser. Vite proxies `/api/*` requests to `http://127.0.0.1:8000`.

### 3. Production Build (Optional)

```bash
cd frontend
npm run build
```

Once built, `backend/server.py` automatically serves `frontend/dist` directly on `http://127.0.0.1:8000`.

## Running Tests

```bash
cd backend
python -m unittest test_model.py
```

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check and active model config |
| `POST` | `/api/predict` | Classify a single email (`{ subject, body }`) |
| `POST` | `/api/batch` | Classify up to 100 emails at once |
| `POST` | `/api/train` | Retrain with custom hyperparameters |
| `GET` | `/api/metrics` | Accuracy, precision, recall, F1, confusion matrix, ROC |
| `GET` | `/api/compare` | Benchmark n-gram ranges side by side |
| `GET` | `/api/ngrams` | Top discriminative spam/ham n-grams (`order`, `q`, `limit`) |
| `GET` | `/api/dataset` | Browse/filter corpus (`label`, `q`) |
| `POST` | `/api/dataset/add` | Append a labeled email and retrain live |
