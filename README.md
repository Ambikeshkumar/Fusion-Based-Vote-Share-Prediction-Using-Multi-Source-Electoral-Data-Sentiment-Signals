# Fusion-Based Vote Share Prediction Using Multi-Source Electoral Data & Sentiment Signals

This repository contains the full research workflow, codebase, and thesis implementation for a **hybrid vote-share prediction framework** applied to the **Bihar Legislative Assembly Elections**.  
The project combines **multi-source electoral data**, **rule-based political domain knowledge**, and **digital sentiment signals** to generate constituency-level vote share estimates.

---

## 🚀 Project Overview

Election-related information in India is fragmented across platforms such as **ECI**, **MyNeta**, **Census**, and **DES**, each using inconsistent formats (PDFs, scanned tables, unstructured text).  
This project builds a **unified, analysis-ready dataset** and develops a **fusion-based prediction model** that integrates:

- **Machine Learning (GBM + RF + Ridge Ensemble)**  
- **A Politically Informed Rule-Scoring Layer**  
- **Sentiment Adjustment Using YouTube & News Signals**

The model is designed for **explainability, reproducibility, and practicality** — it does *not* rely on costly surveys.

---

## 🧩 Key Features

### 1️⃣ Data Engineering Pipeline
- Automated extraction from **ECI PDFs**, **MyNeta affidavits**, **Census**, and **DES**.
- Cleaning + merging of 100+ indicators.
- Constituency-wise mapping of demographics & candidate attributes.

### 2️⃣ Feature Engineering
- Historical turnout patterns  
- Anti-incumbency & swing markers  
- Candidate-level financial, criminal, and demographic attributes  
- Caste asymmetry & alliance encodings  
- Volatility and competitiveness indicators  

### 3️⃣ Hybrid Prediction Model
A **three-layer fusion pipeline**:

1. **ML Layer:** GBM + Random Forest → stacked with RidgeCV  
2. **Rule-Based Layer:** Political domain signals (alliances, incumbency, caste fit, fragmentation)  
3. **Sentiment Layer:** Online content polarity from YouTube titles & headlines  

Final prediction = **0.75 × ML + 0.25 × Rule**, then sentiment-adjusted.

### 4️⃣ Mahua Case Study (2025)
- Model applied to real election cycle  
- Pre–post sentiment analysis  
- Comparison against official results  
- Error benchmarking vs. exit polls

---

## 📁 Repository Structure

```
/README.md
/thesis/
   └── Fusion-Based_Vote_Share_Prediction_Thesis.pdf
/data/
   /raw/                # Raw ECI, MyNeta, Census, DES data (not publicly included)
   /processed/          # Cleaned master dataset
/src/
   preprocessing.py
   features.py
   model_fusion.py
   sentiment.py
   evaluate.py
/notebooks/
   exploratory_analysis.ipynb
   reproduce_results.ipynb
/docs/
   methodology.md
   data_dictionary.md
requirements.txt
LICENSE
```

---

## 🛠️ Quick Start

### 1. Create environment
```bash
pip install -r requirements.txt
```

### 2. Run preprocessing
```bash
python src/preprocessing.py    --input data/raw    --output data/processed/master.csv
```

### 3. Generate features
```bash
python src/features.py    --input data/processed/master.csv    --output data/processed/features.csv
```

### 4. Train fusion model
```bash
python src/model_fusion.py    --train data/processed/features.csv    --out models/
```

### 5. Apply sentiment layer
```bash
python src/sentiment.py
```

### 6. Evaluate
```bash
python src/evaluate.py
```

---

## 📊 Why This Approach Works

✔ Avoids *survey cost* by relying purely on public-domain data  
✔ Combines *quantitative ML* with *political logic* for better realism  
✔ Captures *digital mood* using sentiment signals  
✔ Designed to scale to any state/constituency with available open data  

---

## 📉 Limitations

- Sentiment sources may not perfectly represent rural voter opinions  
- MyNeta affidavit data can sometimes be incomplete  
- Caste composition proxies involve uncertainty  
- No ground survey validation (model compared only with election outcome)

---

## 📘 Thesis Reference

Full thesis PDF is included in `/thesis/`.  
It contains detailed methodology, diagrams, mathematical formulations, and error analysis.

---

## 📜 License

Choose your preference:

- **MIT License** (recommended for code)  
- **CC BY-NC 4.0** (for thesis & documentation)

---

## 👤 Author

**Ambikesh Kumar**  
Bihar • Machine Learning & Data Engineering  

---

## ⭐ If this project helped you, please star the repo!
