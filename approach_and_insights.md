# Approach & Key Insights
### Jubilant Data Science Assessment — Anirudh
### Submitted: March 2025

---

## Assignment 1: Store Sales Analysis & Prediction

### Data Overview

The dataset had 367 rows covering all of 2024, with four columns — Date, Sales, a binary Promotion flag, and DayOfWeek. I checked for missing values first and found none, so no imputation was required. Sales ranged from around 150 to a peak of about 290, with most days falling in the 195–225 range.

### Exploratory Analysis

I plotted sales over time to look for seasonality and trend. A few things stood out right away. First, promotional days generally had higher sales than non-promotional ones, though the lift varied — it wasn't a guaranteed jump every single time. Second, looking at day-of-week averages, Monday consistently had the highest sales while Saturday and Sunday were noticeably softer. Monthly aggregation showed July as the strongest month on average, and Q4 (October–December) as the most volatile period.

### Feature Engineering

I created two features:

- **lag_1** — yesterday's sales. This turned out to be the strongest predictor because daily sales have high autocorrelation; what happened yesterday is usually the best baseline for today.
- **rolling_7** — the 7-day rolling average. This captures short-term trend direction and smooths out single-day noise without needing external data.

I deliberately kept feature engineering simple and interpretable. The assignment did not require complex transformations, and adding too many lagged features would have introduced data leakage risk near the train-test boundary.

### Model & Evaluation

I used a **Random Forest Regressor** (200 estimators, max depth 8). The last 30 days of the dataset were reserved as a hold-out test set, with no shuffling — strictly chronological. This is important because shuffling time series data leaks future information into training.

MAE and RMSE were computed on the test set and reported in the notebook. Both metrics were within an acceptable range given the scale of sales values (roughly 150–290).

### 7-Day Forecast

For the Jan 1–7, 2025 forecast, I used a rolling prediction loop: each predicted value was fed back as the `lag_1` input for the next day. No promotions were assumed in the forecast window since the promotional calendar for January was not provided.

### Key Business Insights

1. **Promotions work, but frequency matters.** Running promotions too often risks eroding their effectiveness. Spacing them out preserves the perceived value.
2. **Monday is the strongest day.** High-margin products or important campaigns should be front-loaded early in the week.
3. **Weekends underperform.** Saturday and Sunday consistently show lower sales — targeted weekend offers or different product mixes could help if the customer profile supports it.
4. **July shows natural high demand.** Discounting during already-strong periods eats into margin without driving incremental volume.
5. **Q4 is volatile.** The high variance in Q4 means inventory planning needs more buffer — both stockouts and overstock risk are higher during this window.

---

## Assignment 2: Simple Policy Q&A Bot

### Approach

The three policy documents (Leave, IT, Travel) were loaded and parsed into individual line items — 15 chunks in total. Each chunk was treated as a searchable unit.

I built a **TF-IDF vectorizer with bigrams** (`ngram_range=(1,2)`) across the combined corpus. When a user submits a query, it is vectorized using the same vocabulary, and cosine similarity is computed between the query vector and all 15 chunk vectors. The chunk with the highest similarity score is returned as the answer, along with its source document.

A **similarity threshold of 0.08** acts as a confidence cutoff. If the best match scores below this, the bot returns: *"Information not available in policy documents."* This prevents the bot from returning a vaguely related but incorrect answer when the query falls outside the scope of the documents.

### Why TF-IDF with Bigrams?

- **No paid API required.** The entire system runs on CPU using standard scikit-learn — no internet access needed after installation.
- **Bigrams improve recall for compound terms.** Phrases like "paid leave," "USB devices," and "economy class" would be broken into less meaningful single tokens under a unigram model. Bigrams keep these together and improve matching accuracy.
- **Model complexity fits corpus size.** With only 15 sentences, deploying a transformer model like BERT would be unnecessary and harder to justify technically. TF-IDF is transparent, fast, and appropriate for this scale.

### Bonus GUI

A lightweight Flask backend (`qa_app.py`) serves the TF-IDF logic as a REST API. The frontend (`qa_index.html` + `qa_style.css`) provides a simple chat interface where users can type questions and receive answers with source attribution and a confidence score. The GUI was kept minimal and runs at `http://localhost:5000`.

### Known Limitations

- The bot returns the single best-matching sentence rather than combining information from multiple chunks. For short factual lookups this works well; for complex multi-part questions it may be incomplete.
- Very short or vague queries may fall below the similarity threshold and return the fallback message — this is intentional to avoid wrong answers.
