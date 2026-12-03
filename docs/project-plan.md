# Do Sectors Describe How Stocks Move?

Living project plan. Edit as things change and log changes in the Decisions log at the bottom.

**Start:** Wed 18 Nov 2026
**Proof of concept:** Fri 27 Nov 2026
**Final deadline:** Fri 11 Dec 2026
**Presentation:** TBC
**Budget:** ~60 hours

---

## 1. Research question

How well do official sectors describe how S&P 500 stocks actually move, which stocks behave unlike their sector, and how stable are those groupings?

Three sub-questions every result should map back to:
1. **Which sectors move as coherent groups?**
2. **Which sectors do not?**
3. **Which companies behave unlike their label, and where do they belong instead?**

---

## 2. Data

| Source | What | How |
|---|---|---|
| Yahoo Finance (`yfinance`) | ~2 years of daily closing prices for S&P 500 stocks | API, saved to Parquet after first fetch so reruns don't hit the API |
| Wikipedia | S&P 500 constituents with GICS sector | Scraped with `requests` + BeautifulSoup into a Polars DataFrame |

Merged on ticker. Stocks with significant missing price history are dropped.

Fallback if yfinance rate-limits: a smaller set of ~100 stocks.

---

## 3. Pipeline

### 3.1 Data processing (Polars)
- Convert both sources with `pl.from_pandas()` and merge on ticker
- Drop stocks with too much missing history (define threshold, e.g. >5% missing days)
- Sort by ticker and date, compute daily returns with `pl.col("close").pct_change().over("ticker")` using the lazy API
- Use `.explain(optimized=False)` vs `.explain()` to show how Polars rewrites the plan
- Pivot long to wide: stocks x days matrix (`returns.pivot(on="date", index="ticker", values="ret")`)
- Handle nulls left after the pivot

### 3.2 Baseline (pandas/matplotlib level, familiar tools)
- Correlation heatmap sorted by sector
- Average within-sector vs cross-sector correlation per sector

### 3.3 Clustering (scikit-learn)
- Standardize returns
- PCA; reason about the first component (overall market movement) and how to handle it
- KMeans, choosing k with silhouette scores
- Silhouette score using KMeans labels vs using official sector labels

### 3.4 Clusters vs sectors
- Cluster x sector crosstab
- First list of stocks outside their sector's cluster

### 3.5 Stability analysis (multiprocessing)

**Bootstrap (main stability test: real or noise?)**
- ~200 KMeans runs, each on trading days resampled with replacement
- Co-clustering matrix: for each pair of stocks, fraction of runs where they share a cluster (compares pairs, so arbitrary cluster labels don't matter)
- **Sector coherence score** = average co-clustering between stocks within a sector
- **Stock fit score** = a stock's average co-clustering with its own sector peers, plus which sector it co-clusters with most

**Rolling windows (do groupings change over time?)**
- Two window lengths: **3 months (~63 trading days)** and **6 months (~126 trading days)**
- Slide by 1 month (~21 trading days): roughly 22 windows (3m) and 19 windows (6m)
- KMeans per window, sector coherence score per window
- Compare: shorter windows react faster but are noisier; longer windows are smoother but slower to show change

**Parallelism**
- `concurrent.futures.ProcessPoolExecutor`, one task per bootstrap sample or window
- `threadpoolctl.threadpool_limits(1)` inside each worker to avoid oversubscription
- Benchmark three setups: 1 process x all threads, N processes x default threads (oversubscribed), N processes x 1 thread
- Note: Polars is already multithreaded, so only the KMeans runs are parallelised

---

## 4. Visualizations

### Core (answer the research question)
| # | Visual | Answers |
|---|---|---|
| 1 | **Co-clustering heatmap**, stocks sorted by sector. Coherent sectors = bright diagonal blocks. Headline visual | Which sectors move together, which don't |
| 2 | **Sector coherence bar chart**, 11 sectors ranked, with correlation baseline beside each | Ranking of coherent vs incoherent sectors |
| 3 | **Cluster x sector heatmap** | How sectors map onto clusters (split sectors, merged sectors) |
| 4 | **Plotly interactive PCA map**, coloured by sector, misfits highlighted, hover shows company, sector, fit score | Which companies behave unlike their label |
| 5 | **Misfit table / dot plot**, top 15 to 20 lowest fit scores with the sector they actually cluster with | Which companies, and where they belong |
| 6 | **Sector coherence over time**, line chart per sector, 3m vs 6m windows | Whether coherence changes over time |

### Supporting (method is sound)
- Silhouette score vs k
- Silhouette: clusters vs official sectors
- Baseline correlation heatmap sorted by sector

### Appendix / process book
- Multiprocessing speedup plot
- Polars `.explain()` plan comparison, optional lazy vs eager timing on Parquet

---

## 5. New learning (Novelty)
- **Polars:** expressions, no index, window functions (`.over`), lazy API and query optimisation, pivot
- **scikit-learn:** StandardScaler, PCA, KMeans, silhouette score
- **Stability analysis:** bootstrap resampling, co-clustering matrix, rolling windows
- **Parallelism:** processes vs threads, GIL, oversubscription, `ProcessPoolExecutor`, `threadpoolctl`
- **Plotly:** interactive scatter with hover

## 6. Future work (out of scope)
- Supervised classifier predicting sector from returns
- Portfolio backtest (sector vs cluster diversification)
- t-SNE map, ARI/NMI scores
- Third data source (fundamentals, VIX, FRED rates)

---

## 7. Deliverables

| # | Deliverable | Requirements | Due | Status |
|---|---|---|---|---|
| 1 | Proposal | Max 200 words incl. research question, defended in person. Flag scope changes (Polars, multiprocessing, stability) | Done | Updated 25 Nov, flag changes at PoC |
| 2 | Proof of concept | Substantial progress, discussed in class | Fri 27 Nov | In progress: 3.1 data pipeline, 3.2 baseline (25 Nov), 3.3 clustering (26 Nov), 3.4 clusters vs sectors and 3.5 stability (3 Dec) done |
| 3 | Final notebook | Runs top to bottom, well organised, clear reproduction steps | Fri 11 Dec | Notebooks 01-05 run top to bottom; 05 holds the conclusion |
| 4 | Project description | Max 1000 words: question, data, approach | Fri 11 Dec | |
| 5 | Process book | Short daily entries (see template below) | Fri 11 Dec | Ongoing |
| 6 | Presentation | Ungraded but mandatory | TBC | |
| 7 | GitHub repo | Code there throughout, README + requirements | Ongoing | README, requirements, src/, notebooks 01-03 committed; notebooks 04-05 + src/compare.py, stability.py, workers.py ready to commit |

Missing a deadline or discussion can mean failing the course.

### Grading reminder
Grade = (Question + Complexity + Novelty + Quality) / 12 x 9 + 1. Each criterion 0 to 3, each point = 0.75 of a grade.
- **Question:** every analysis ties back to the 3 sub-questions
- **Complexity:** two sources merged, scraping + API, interactivity, stability analysis
- **Novelty:** show understanding, not just `.fit()`. Process book is the evidence
- **Quality:** runs top to bottom, clear conclusion answering the question

---

