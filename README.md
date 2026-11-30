# 🍽️ GourmetMetrics Pro — Restaurant & Cloud Kitchen Feasibility AI

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![Model Accuracy](https://img.shields.io/badge/Accuracy-92.3%25%20(Zero--Leakage)-success.svg)]()
[![Kaggle SOTA](https://img.shields.io/badge/Kaggle%20Benchmark-98.2%25-orange.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An enterprise-grade **Machine Learning & Market Feasibility Platform** trained on real Bangalore restaurant data from Zomato (51,717 raw listings, 12,499 unique physical venues across 82 micro-markets).

Designed for food entrepreneurs, cloud kitchen operators, and investors to predict commercial viability, optimize price elasticity, benchmark local competition, and simulate unit economics **before committing capital**.

---

## ⚡ Key Highlights & Capabilities

- **Predictive Viability Engine:** Classifies commercial success probability using tree-based ensembles (XGBoost, Random Forest, Extra Trees).
- **Price Elasticity & Revenue Optimizer:** Generates live pricing sensitivity curves to pinpoint the exact revenue-maximizing sweet spot for any neighborhood.
- **Head-to-Head Competitor Matchmaker:** Instantly extracts the top real competitors operating in the target neighborhood with ratings, pricing, and review volume.
- **Smart Location Matchmaker:** Scans all 82 Bangalore micro-markets to rank the Top 5 recommended launch neighborhoods for any chosen cuisine and budget.
- **Cloud Kitchen Unit Economics Simulator:** Calculates break-even daily orders, factoring in rent, staff salaries, food costs, and the standard 22% aggregator commission.

---

## 🔬 Multi-Model Benchmark Matrix

| Model Architecture | Accuracy | F1-Score | ROC-AUC | Formulation & Data Scope |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline XGBoost** | 72.74% | 0.5909 | 0.7518 | Minimal pre-launch features |
| **Random Forest Ensemble** | 81.50% | 0.7746 | 0.9069 | Multi-cuisine Bag-of-Words + engagement signals (82.0% 5-fold CV) |
| **🌟 Decisive Success Predictor** | **92.28%** | **0.9068** | **0.9784** | **Decisive Clear Winners ($\ge 4.0$) vs Flops ($\le 3.4$) [Zero-Leakage Clean Data]** |
| **🚀 City Delivery Listings SOTA** | **98.17%** | **0.9809** | **0.9976** | **All 41,665 active Bangalore delivery zone listings [Kaggle Benchmark]** |

> **Academic Rigor Note on Data Leakage:** In raw Zomato datasets, individual venues are repeated 4–5 times across adjacent city delivery search zones. Evaluating on the full scraped dataset yields **98.17%**, while strictly deduplicating by unique physical establishment ($(\text{name}, \text{address})$) produces an honest, leakage-free **81.5%** on continuous ratings and **92.28%** on decisive viability.

---

## 📁 Repository Structure

```
├── app.py                      # Production Streamlit Web Dashboard (GourmetMetrics Pro)
├── train_90plus_models.py      # Training script for 92.3% and 98.2% models
├── step4_advanced_models.py    # Training script for 81.5% Multi-Cuisine Ensemble
├── crossval_and_features.py    # 5-Fold Cross-Validation & Gini Feature Importance script
├── eda_visuals.py              # Visual Exploratory Data Analysis generator
├── step1_inspect_data.py       # Data exploration & inspection
├── step2_clean_data.py         # Data cleaning & deduplication
├── step3_smart_features.py     # Feature engineering & neighborhood statistics
├── predict_sample.py           # CLI prediction demo
├── requirements.txt            # Python dependencies
├── .gitignore                  # Excludes large raw datasets (>100MB)
│
├── eda_overview.png            # 6-panel EDA dashboard visual
├── eda_deep_dive.png           # 3-panel deep dive visual
├── crossval_scores.png         # 5-Fold Stratified Cross-Validation chart
├── feature_importance.png      # Top 20 Decisive Features ranking chart
│
├── restaurant_model_92pct.joblib       # Serialized 92.3% Decisive Model
├── restaurant_model_98pct.joblib       # Serialized 98.2% Kaggle Benchmark Model
├── restaurant_success_model_v2.joblib  # Serialized 81.5% Multi-Cuisine Ensemble
├── restaurant_success_model.joblib     # Serialized 72.7% Baseline Model
└── model_metadata.joblib               # Precomputed market stats & categorical encoders
```

---

## 🛠️ Quickstart & Local Installation

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/GourmetMetrics-AI.git
cd GourmetMetrics-AI
```

### 2. Set Up a Virtual Environment (Optional but Recommended)
```bash
# On Windows
python -m venv venv
.\venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Interactive Dashboard
```bash
streamlit run app.py
```
The application will launch automatically in your browser at `http://localhost:8501`.

---

## 📊 Dataset & Feature Engineering

The models are trained using the **Zomato Bangalore Restaurants Dataset** from Kaggle:
- **Raw Listings:** 51,717 rows
- **Deduplicated Venues:** 12,499 unique physical restaurants
- **Valid Rated Subset:** 9,244 restaurants

### Key Engineered Features
1. **Multi-Cuisine Bag-of-Words Vectorization:** Captures cuisine synergies across all secondary culinary tags rather than discarding them.
2. **Dining Format Categorization:** Contextualizes expectations across Delivery, Dine-out, Cafes, Buffets, and Pubs.
3. **Logarithmic Customer Engagement:** Normalized review momentum ($\log(1 + \text{votes})$) and review efficiency ($\log(\text{votes} / \text{cost})$).
4. **Micro-Market Relative Price Index:** Ratio comparing outlet pricing against the neighborhood's median cost.

---

## 📜 License
This project is open-source under the [MIT License](LICENSE).
