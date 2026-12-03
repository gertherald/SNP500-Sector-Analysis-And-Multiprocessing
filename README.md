# Do Sectors Describe How Stocks Move?

How well do official GICS sectors describe how S&P 500 stocks actually move, which stocks behave unlike their sector, and how stable are those groupings? Stocks are clustered by their daily returns and the clusters are compared with their sectors.

## Data
- **Prices:** about two years of adjusted daily closes (2024-11-18 to 2026-11-18) from Yahoo Finance via `yfinance`
- **Sectors:** current S&P 500 constituents with GICS sector, scraped from Wikipedia

## Setup
Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Notebooks
Run them in order: each notebook reads the files written by the ones before it.

| Notebook | Question | Method | Main output |
|---|---|---|---|
| `01_data_pipeline` | Get clean daily returns | Scrape sectors (BeautifulSoup), download prices (yfinance), one lazy Polars query: join, drop incomplete stocks, daily returns with `.over()`, pivot to stocks x days | `returns_matrix.parquet`, `sectors.parquet` |
| `02_baseline` | Do stocks move more with their own sector? | Correlation of every pair of stocks; within-sector vs cross-sector correlation per sector | Correlation heatmap sorted by sector, sector ranking |
| `03_clustering` | What groups does the data find without labels? | Standardise each stock, PCA with a shuffle test (Horn's method) for the number of components, KMeans with 11 clusters, silhouette scores for clusters vs sectors | `clusters.parquet` |
| `04_clusters_vs_sectors` | Where does each sector end up? | Cluster x sector crosstab, home cluster and purity per sector, stocks outside their home cluster, comparison of three coherence measures | Crosstab heatmap, first misfit list |
| `05_stability` | Are the groupings solid, and do they change over time? | 200 bootstrap runs, co-clustering of every pair (Polars self-join), sector coherence and stock fit scores, rolling 3- and 6-month windows with bootstrap bands, parallel runs with `ProcessPoolExecutor` and a benchmark | Co-clustering heatmap, coherence ranking, misfit plot, interactive Plotly map, coherence over time, **conclusion** |

## Run
Start Jupyter from the project root and open the notebooks in order:

```bash
jupyter notebook notebooks/
```

Or run all five from the command line, top to bottom:

```bash
cd notebooks
for nb in 01_data_pipeline 02_baseline 03_clustering 04_clusters_vs_sectors 05_stability; do
    jupyter nbconvert --to notebook --execute --inplace "$nb.ipynb"
done
```

Or run only the data pipeline from the project root:

```bash
python -m src.data
```

- The first run downloads data (about a minute) and caches it in `data/raw/` as Parquet. Later runs load the cache. To download again, call `data.run_pipeline(force_refresh=True)`.
- Notebook 05 takes about three minutes, mostly the benchmark, which runs the same 1,170 clustering jobs five ways. Timings depend on the machine; set the number of worker processes with `N_WORKERS` in `src/config.py` (4 = the performance cores of the Mac used here).

## Main findings
- **Coherent sectors:** Energy and Utilities move as groups on every measure, across bootstrap runs and time windows.
- **Loose sectors:** Industrials, Communication Services, Consumer Discretionary and Materials. Industrials, Materials and Consumer Discretionary blend into one cyclical group.
- **Misfits come in sub-industries:** data centre related companies (data centre REITs, power producers, electrical equipment) move with technology; telecoms and restaurants with consumer staples; agricultural traders with energy.
- **Over time:** the ranking of sectors is stable; Utilities became clearly more coherent during the period.

## Outputs
| File | Contents |
|---|---|
| `data/raw/sp500_sectors.parquet` | ticker, company, sector, sub_industry |
| `data/raw/prices.parquet` | date, ticker, close, volume (long format) |
| `data/processed/returns_long.parquet` | one row per stock-day with daily return |
| `data/processed/returns_matrix.parquet` | stocks x days matrix of daily returns |
| `data/processed/sectors.parquet` | sectors of the stocks kept after cleaning |
| `data/processed/clusters.parquet` | ticker, sector, KMeans cluster and PCA scores per stock |
| `data/processed/stock_fit.parquet` | fit score per stock and the sector it fits best (bootstrap) |

## Layout
```
src/config.py      fixed dates, thresholds, seed, paths
src/data.py        data pipeline (Polars)
src/baseline.py    correlation baseline: heatmap, within vs cross-sector correlation
src/clustering.py  standardising, PCA with shuffle noise check, KMeans, silhouette scores
src/compare.py     clusters vs sectors: crosstab, home cluster per sector, stocks outside it
src/stability.py   bootstrap, co-clustering, sector coherence, stock fit, rolling windows, benchmark
src/workers.py     one clustering run, kept light for the worker processes
notebooks/         analysis notebooks, run in order
docs/              proposal, process book
data/              cached and processed data (not in git)
```

## Note on reproducibility
Settings live in `src/config.py`. Wikipedia reflects the index as of the download date, so re-downloading later can change the stock list. Keep the cached `data/raw/` files to reproduce results exactly.
