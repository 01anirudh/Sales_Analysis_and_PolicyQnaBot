# Jubilant Data Science Assessment

Two assignments covering sales forecasting and an NLP-based policy Q&A bot.

---

## Assignment 1 — Store Sales Analysis & Prediction

**File:** `Assignment1_Sales_Analysis.ipynb`  
**Data:** `sales_data.csv` (367 days of 2024 — Date, Sales, Promotion, DayOfWeek)

### What it does
| Step | Description |
|---|---|
| EDA | Missing value check, sales over time, promo vs non-promo, day-of-week patterns |
| Feature Engineering | `lag_1` (previous day's sales), `rolling_7` (7-day rolling mean) |
| Train / Test Split | Last 30 days as test set — strictly chronological, no shuffle |
| Model | Random Forest Regressor (200 trees, max depth 8) |
| Evaluation | MAE and RMSE on the test set |
| Forecast | Next 7 days (Jan 1–7, 2025) via rolling prediction |
| Insights | 5 business insights based on EDA and model findings |

### Key findings
1. Promotions drive a clear sales lift — but spacing matters
2. Mondays consistently outperform the rest of the week
3. Weekends (Sat/Sun) underperform — opportunity for targeted offers
4. July shows a natural demand spike — avoid over-discounting
5. Q4 is the most volatile — tighter inventory management needed

---

## Assignment 2 — Simple Policy Q&A Bot

**File:** `Assignment2_Policy_QA.ipynb`  
**Bonus GUI:** `qa_app.py` + `qa_index.html` + `qa_style.css`  
**Data:** `leave_policy.txt`, `it_policy.txt`, `travel_policy.txt`

### What it does
- Parses 3 policy documents into 15 retrievable chunks
- Builds a **TF-IDF index** with bigrams (`ngram_range=(1,2)`)
- On each query: computes cosine similarity, returns the best-matching chunk + source document
- Similarity threshold of **0.08** — below it, returns *"Information not available in policy documents."*

### Why TF-IDF with bigrams?
- No paid API or GPU required — runs on standard scikit-learn
- Bigrams match compound terms like *"paid leave"*, *"USB devices"*, *"economy class"*
- Appropriate for a 15-sentence corpus — heavier models (BERT etc.) would be overkill

### Running the GUI (bonus)
```bash
python qa_app.py
```
Open **http://localhost:5000** — interactive chat UI with source labels and confidence scores.

---

## Setup

```bash
# All packages used are standard Anaconda libraries
pip install flask  # only needed for the GUI
```

**Required:** Python 3.12 (Anaconda), numpy < 2, pandas, scikit-learn, matplotlib

---

## File Structure

```
Assesment-v1/
├── Assignment1_Sales_Analysis.ipynb   # Assignment 1 notebook
├── Assignment2_Policy_QA.ipynb        # Assignment 2 notebook
├── sales_data.csv                     # Sales dataset
├── leave_policy.txt                   # Policy document
├── it_policy.txt                      # Policy document
├── travel_policy.txt                  # Policy document
├── qa_app.py                          # Flask backend (bonus GUI)
├── qa_index.html                      # Chat UI (bonus GUI)
├── qa_style.css                       # Stylesheet for chat UI
├── approach_and_insights.md           # Summary of approach & key insights
└── README.md                          # This file
```
