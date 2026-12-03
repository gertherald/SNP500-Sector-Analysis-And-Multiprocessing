"""Stability: are the clusters solid, and do they change over time?

1. run_seeds()                one seed per run (one run = workers.one_run)
2. bootstrap()                many runs on the full period (single process)
3. labels_long()              runs x stocks array -> long Polars table
4. coherence()                within, cross and gap per sector, from cluster counts (Polars)
5. summarise_coherence()      median and 5-95% band over runs
6. co_clustering()            share of runs in which each pair of stocks is together (Polars self-join)
7. co_matrix()                the pairs as a stocks x stocks numpy matrix, for the heatmap
8. stock_fit()                each stock's fit with its sector, and the sector it fits best
9. window_components()        Horn's shuffle test inside every rolling window
   window_jobs(), run_jobs()  rolling windows x bootstrap runs, serial or with processes
10. plots                     co-clustering heatmap, coherence bars, misfit dot plot, PCA map,
                              coherence over time, benchmark
"""

import time  # wall-clock timing for the benchmark
from concurrent.futures import ProcessPoolExecutor  # run jobs in several processes

import matplotlib.pyplot as plt  # static plots
import numpy as np  # arrays
import plotly.express as px  # interactive plots
import polars as pl  # data processing
from matplotlib.colors import LinearSegmentedColormap  # to build our own colour scale

from src import clustering, config, workers  # shuffle test from 03; settings; one run (light module for workers)
from src.baseline import BLUE, GREY, ORANGE  # same colours as the earlier charts

INK = "#191919"  # dark text and reference lines
GRID = "#dddddd"  # light grid lines


# ---------------------------------------------------------------------------
# 1. Seeds
# ---------------------------------------------------------------------------
def run_seeds(n_runs: int) -> np.ndarray:
    """One seed per run, all derived from the project seed so every rerun is identical."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    return rng.integers(0, 2**31 - 1, size=n_runs)


# ---------------------------------------------------------------------------
# 2. Bootstrap on the full period (one process)
# ---------------------------------------------------------------------------
def bootstrap(returns: np.ndarray, n_runs: int, n_components: int) -> np.ndarray:
    """Repeat one_run n_runs times, one after another. Returns an array of shape runs x stocks."""
    seeds = run_seeds(n_runs)
    return np.array([workers.one_run(returns, n_components, int(seed)) for seed in seeds])


# ---------------------------------------------------------------------------
# 3. From an array of labels to a long table
# ---------------------------------------------------------------------------
def labels_long(runs: np.ndarray, labels: pl.DataFrame) -> pl.DataFrame:
    """runs x stocks array -> one row per (run, stock) with ticker, sector and cluster."""
    n_runs, n_stocks = runs.shape
    return pl.DataFrame(
        {
            "run": np.repeat(np.arange(n_runs), n_stocks),  # 0,0,0,...,1,1,1,...
            "ticker": np.tile(labels["ticker"].to_numpy(), n_runs),  # the stocks, once per run
            "sector": np.tile(labels["sector"].to_numpy(), n_runs),
            "cluster": runs.ravel(),  # all labels, run by run
        }
    )


# ---------------------------------------------------------------------------
# 4. Sector coherence from cluster counts
# ---------------------------------------------------------------------------
def coherence(long: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """Within, cross and gap per sector, for every group given by `keys` (e.g. ["run"]).

    No pairs are listed: a cluster holding n stocks of a sector contains n*(n-1)/2 pairs
    of that sector, so pairs can be counted from the cluster sizes.
      within = sector pairs that share a cluster / all pairs inside the sector
      cross  = (sector stock, other-sector stock) pairs sharing a cluster / all such pairs
      gap    = within - cross: how much more the sector sticks together than chance
    """
    return (
        long.lazy()
        .group_by(*keys, "sector", "cluster")
        .agg(pl.len().alias("n_sc"))  # stocks of this sector in this cluster
        .with_columns(
            pl.col("n_sc").sum().over(*keys, "cluster").alias("n_c"),  # cluster size
            pl.col("n_sc").sum().over(*keys, "sector").alias("n_s"),  # sector size
            pl.col("n_sc").sum().over(keys).alias("n_all"),  # all stocks
        )
        .group_by(*keys, "sector")
        .agg(
            # sector pairs inside each cluster, summed over clusters
            (pl.col("n_sc") * (pl.col("n_sc") - 1) / 2).sum().alias("within_together"),
            # (this sector, other sector) pairs inside each cluster, summed over clusters
            (pl.col("n_sc") * (pl.col("n_c") - pl.col("n_sc"))).sum().alias("cross_together"),
            pl.col("n_s").first(),
            pl.col("n_all").first(),
        )
        .with_columns(
            (pl.col("within_together") / (pl.col("n_s") * (pl.col("n_s") - 1) / 2)).alias("within"),
            (pl.col("cross_together") / (pl.col("n_s") * (pl.col("n_all") - pl.col("n_s")))).alias("cross"),
        )
        .with_columns((pl.col("within") - pl.col("cross")).alias("gap"))
        .select(*keys, "sector", "within", "cross", "gap")
        .collect()
    )


# ---------------------------------------------------------------------------
# 5. Median and band over runs
# ---------------------------------------------------------------------------
def summarise_coherence(per_run: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """Median within, cross and gap over the runs, plus the 5-95% band of the gap."""
    return (
        per_run.group_by(*keys, "sector")
        .agg(
            pl.col("within").median(),
            pl.col("cross").median(),
            pl.col("gap").median(),
            pl.col("gap").quantile(0.05).alias("gap_low"),  # 5% of runs are below this
            pl.col("gap").quantile(0.95).alias("gap_high"),  # 5% of runs are above this
        )
        .sort(*keys, "gap", descending=[False] * len(keys) + [True])  # most coherent first
    )


# ---------------------------------------------------------------------------
# 6. Co-clustering of every pair (Polars self-join)
# ---------------------------------------------------------------------------
def co_clustering(long: pl.DataFrame, n_runs: int) -> pl.LazyFrame:
    """For each pair of stocks: the share of runs in which they are in the same cluster.

    Joining the table with itself on (run, cluster) gives every pair that shares a
    cluster in a run. Counting a pair over all runs and dividing by the number of runs
    gives its co-clustering. Pairs that were never together do not appear (value 0).
    Returned lazy, so the query plan can be inspected with .explain().
    """
    left = long.lazy().select("run", "cluster", "ticker")
    right = left.rename({"ticker": "other"})
    return (
        left.join(right, on=["run", "cluster"])  # every pair inside the same cluster, per run
        .filter(pl.col("ticker") < pl.col("other"))  # each pair once, and no stock with itself
        .group_by("ticker", "other")
        .agg((pl.len() / n_runs).alias("together"))  # share of runs together
    )


# ---------------------------------------------------------------------------
# 7. Pairs -> matrix (for the heatmap)
# ---------------------------------------------------------------------------
def co_matrix(pairs: pl.DataFrame, order: list[str]) -> np.ndarray:
    """Stocks x stocks matrix of co-clustering, rows and columns in the given ticker order."""
    position = {ticker: i for i, ticker in enumerate(order)}  # ticker -> row number
    i = pairs["ticker"].replace_strict(position).to_numpy()  # row of the first stock
    j = pairs["other"].replace_strict(position).to_numpy()  # row of the second stock
    matrix = np.zeros((len(order), len(order)))  # pairs never together stay 0
    matrix[i, j] = pairs["together"].to_numpy()
    matrix[j, i] = pairs["together"].to_numpy()  # same value both ways
    np.fill_diagonal(matrix, 1.0)  # a stock is always with itself
    return matrix


# ---------------------------------------------------------------------------
# 8. Stock fit score
# ---------------------------------------------------------------------------
def stock_fit(pairs: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
    """For every stock: its fit with its own sector, and the sector it fits best.

    fit          = average co-clustering with the other stocks of its own sector (0 to 1)
    belongs_with = the sector whose stocks it shares a cluster with most often
    best_score   = its average co-clustering with that sector
    """
    sector_of = labels.select("ticker", "sector")
    size = sector_of.group_by("sector").agg(pl.len().alias("n_s"))  # stocks per sector
    both_ways = pl.concat(  # each pair as (a, b) and (b, a), so every stock sees all its partners
        [pairs, pairs.rename({"ticker": "other", "other": "ticker"}).select(pairs.columns)]
    )
    per_sector = (
        both_ways.join(sector_of.rename({"ticker": "other", "sector": "other_sector"}), on="other")
        .group_by("ticker", "other_sector")
        .agg(pl.col("together").sum())  # summed co-clustering with that sector's stocks
        .join(sector_of, on="ticker")  # the stock's own sector
        .join(size.rename({"sector": "other_sector"}), on="other_sector")  # size of the other sector
        .with_columns(
            # average over that sector's stocks (not counting the stock itself in its own sector);
            # pairs never together are missing from the sum, which is the same as adding 0
            (pl.col("together") / (pl.col("n_s") - (pl.col("sector") == pl.col("other_sector"))))
            .alias("average")
        )
    )
    own = per_sector.filter(pl.col("sector") == pl.col("other_sector")).select(
        "ticker", pl.col("average").alias("fit")
    )
    best = (
        per_sector.sort("average", descending=True)
        .unique(subset="ticker", keep="first", maintain_order=True)  # highest average per stock
        .select("ticker", pl.col("other_sector").alias("belongs_with"), pl.col("average").alias("best_score"))
    )
    return (
        labels.join(own, on="ticker", how="left")
        .join(best, on="ticker", how="left")
        .with_columns(pl.col("fit").fill_null(0.0))  # never with a sector peer: fit 0
        .sort("fit")  # worst fit first
    )


# ---------------------------------------------------------------------------
# 9. Rolling windows x bootstrap runs
# ---------------------------------------------------------------------------
def window_components(returns: np.ndarray, dates: list[str]) -> pl.DataFrame:
    """Horn's shuffle test (notebook 03) in every rolling window: how many components are real?

    A window has far fewer days than the full period, so chance alone makes bigger
    components and fewer real ones beat it. Returns one row per window.
    """
    rows = []
    for length_name, length in config.WINDOW_LENGTHS.items():  # "3m": 63, "6m": 126
        max_components = min(config.MAX_COMPONENTS, length - 1)  # cannot have more components than days
        for window, start in enumerate(range(0, returns.shape[1] - length + 1, config.WINDOW_STEP)):
            z = clustering.standardise_rows(returns[:, start : start + length])  # this window only
            pca, _ = clustering.fit_pca(z, max_components)  # real data
            shuffled = clustering.shuffled_variance(z, config.N_SHUFFLES, max_components)  # pure chance
            threshold = clustering.noise_threshold(shuffled, config.NOISE_PERCENTILE)
            n_real = clustering.count_real_components(pca.explained_variance_ratio_, threshold)
            rows.append({"length": length_name, "window": window, "end_date": dates[start + length - 1], "n_real": n_real})
    return pl.DataFrame(rows)


def window_jobs(n_days: int, components: dict[str, int]) -> list[dict]:
    """Every (window length, window, run) combination as a small job description.

    components: number of PCA components to keep for each window length, e.g. {"3m": 9, "6m": 13}.
    """
    seeds = run_seeds(config.N_WINDOW_BOOTSTRAP)  # the same 30 seeds in every window
    jobs = []
    for length_name, length in config.WINDOW_LENGTHS.items():  # "3m": 63, "6m": 126
        starts = range(0, n_days - length + 1, config.WINDOW_STEP)  # first day of each window
        for window, start in enumerate(starts):
            for run, seed in enumerate(seeds):
                jobs.append(
                    {
                        "length": length_name,
                        "window": window,
                        "start": start,
                        "end": start + length,  # one past the last day
                        "n_components": components[length_name],
                        "run": run,
                        "seed": int(seed),
                    }
                )
    return jobs


def run_jobs(
    returns: np.ndarray, jobs: list[dict], setup: str, n_workers: int = config.N_WORKERS
) -> tuple[np.ndarray, float]:
    """Run all jobs in one of four setups. Returns the labels (jobs x stocks) and the seconds taken.

    "serial, all threads":     one process, numpy / scikit-learn free to use every core
    "serial, 1 thread":        one process, one thread: plain one-after-another
    "processes, all threads":  one process per worker, each also free to use every core (oversubscribed)
    "processes, 1 thread":     one process per worker, each limited to 1 thread
    """
    one_thread = setup.endswith("1 thread")
    worker = workers.run_job_one_thread if one_thread else workers.run_job_all_threads
    start = time.perf_counter()
    if setup.startswith("serial"):
        workers.init_worker(returns)  # fill the same global the worker processes use
        results = [worker(job) for job in jobs]
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers, initializer=workers.init_worker, initargs=(returns,)
        ) as pool:
            # chunksize: hand out jobs in batches of 10, fewer messages between processes
            results = list(pool.map(worker, jobs, chunksize=10))
    seconds = time.perf_counter() - start
    return np.array(results), seconds


def window_labels_long(
    jobs: list[dict], results: np.ndarray, labels: pl.DataFrame, dates: list[str]
) -> pl.DataFrame:
    """Long table: length, window, end_date, run, ticker, sector, cluster."""
    info = (
        pl.DataFrame(jobs)
        .with_row_index("job")  # job number = row in `results`
        .with_columns(pl.col("end").map_elements(lambda e: dates[e - 1], return_dtype=pl.String).alias("end_date"))
        .select("job", "length", "window", "end_date", "run")
    )  # end_date: the last trading day in each window
    long = labels_long(results, labels).rename({"run": "job"})  # here every job is one 'run' of labels
    return long.with_columns(pl.col("job").cast(pl.UInt32)).join(info, on="job").drop("job")


# ---------------------------------------------------------------------------
# 10. Plots
# ---------------------------------------------------------------------------
def _clean_axes(ax):
    """Light grid behind the data and no top/right box edges."""
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def plot_co_clustering(matrix: np.ndarray, order: pl.DataFrame):
    """Heatmap of the co-clustering matrix, stocks sorted by sector, lines between sectors."""
    cmap = LinearSegmentedColormap.from_list("white_blue", ["#ffffff", BLUE])  # 0 white, 1 blue
    fig, ax = plt.subplots(figsize=(10, 9))
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Share of runs in the same cluster")

    sector_of = order["sector"].to_list()
    starts = [i for i in range(len(sector_of)) if i == 0 or sector_of[i] != sector_of[i - 1]]
    ends = starts[1:] + [len(sector_of)]
    for start in starts[1:]:  # thin line at every sector boundary
        ax.axhline(start - 0.5, color=INK, linewidth=0.5)
        ax.axvline(start - 0.5, color=INK, linewidth=0.5)
    middles = [(s + e - 1) / 2 for s, e in zip(starts, ends)]  # centre of each sector block
    names = [sector_of[s] for s in starts]
    ax.set_yticks(middles, names, fontsize=8)
    ax.set_xticks(middles, names, fontsize=8, rotation=90)
    ax.set_title("How often two stocks share a cluster over the bootstrap runs")
    fig.tight_layout()
    return fig


def plot_coherence(summary: pl.DataFrame, correlation_gap: pl.DataFrame):
    """Two panels, same sector order: co-clustering gap (with band) and correlation gap (baseline)."""
    data = summary.join(
        correlation_gap.select("sector", pl.col("gap").alias("corr_gap")), on="sector"
    ).sort("gap")  # most coherent at the top
    y = np.arange(data.height)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)

    ax = axes[0]
    ax.barh(y, data["gap"], color=BLUE, height=0.6)
    errors = [data["gap"] - data["gap_low"], data["gap_high"] - data["gap"]]  # distance to band edges
    ax.errorbar(data["gap"], y, xerr=errors, fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    ax.set_yticks(y, data["sector"])
    ax.set_xlabel("Co-clustering gap (within - cross)")
    ax.set_title("Bootstrap: median and 5-95% band")
    _clean_axes(ax)

    ax = axes[1]
    ax.barh(y, data["corr_gap"], color=ORANGE, height=0.6)
    ax.set_xlabel("Correlation gap (within - cross)")
    ax.set_title("Baseline: correlation (notebook 02)")
    _clean_axes(ax)

    fig.suptitle("Which sectors move as a group?")
    fig.tight_layout()
    return fig


def plot_misfits(fit: pl.DataFrame, n: int = 20):
    """Dot plot of the n worst-fitting misfits: fit with own sector vs fit with the best sector."""
    data = fit.filter(pl.col("belongs_with") != pl.col("sector")).head(n).reverse()  # worst at the top
    y = np.arange(data.height)
    names = [f"{t} ({s})" for t, s in zip(data["ticker"], data["sector"])]

    fig, ax = plt.subplots(figsize=(9, 0.35 * data.height + 1.5))
    ax.hlines(y, data["fit"], data["best_score"], color=GREY, linewidth=2)  # line between the two dots
    ax.scatter(data["fit"], y, color=ORANGE, s=40, zorder=3, label="With own sector")
    ax.scatter(data["best_score"], y, color=BLUE, s=40, zorder=3, label="With best-fitting sector")
    for yi, x, sector in zip(y, data["best_score"], data["belongs_with"]):
        ax.text(x + 0.015, yi, sector, va="center", fontsize=8, color=INK)  # name the better sector
    ax.set_yticks(y, names, fontsize=8)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Average share of runs in the same cluster")
    ax.set_title("Stocks that move more with another sector than with their own")
    ax.legend(frameon=False, loc="lower right")
    _clean_axes(ax)
    fig.tight_layout()
    return fig


def plot_pca_map(table: pl.DataFrame):
    """Interactive scatter of PC1 vs PC2, coloured by sector, misfits ringed. Hover shows details."""
    fig = px.scatter(
        table,  # plotly reads Polars tables directly
        x="pc1",
        y="pc2",
        color="sector",
        hover_name="company",
        hover_data={"ticker": True, "fit": ":.2f", "belongs_with": True, "pc1": False, "pc2": False},
        color_discrete_sequence=px.colors.qualitative.Safe,  # colour-blind safe palette
        labels={"pc1": "Component 1 (growth  <->  defensive)", "pc2": "Component 2"},
        title="Stocks on the first two components. Ringed: moves more with another sector",
    )
    fig.update_traces(marker={"size": 7, "opacity": 0.75})
    misfits = table.filter(pl.col("misfit"))
    fig.add_scatter(  # open rings on top of the misfits
        x=misfits["pc1"].to_list(),
        y=misfits["pc2"].to_list(),
        mode="markers",
        marker={"size": 13, "color": "rgba(0,0,0,0)", "line": {"color": INK, "width": 1.2}},
        name="Misfit",
        hoverinfo="skip",  # the coloured dot underneath already has the hover text
    )
    fig.update_layout(template="simple_white", height=600, legend_title_text="")
    return fig


def plot_coherence_over_time(summary: pl.DataFrame):
    """One small panel per sector: median gap over time with its 5-95% band, 3m vs 6m windows."""
    sectors = (
        summary.group_by("sector").agg(pl.col("gap").mean()).sort("gap", descending=True)["sector"].to_list()
    )  # most coherent sector first
    colours = {"3m": ORANGE, "6m": BLUE}
    fig, axes = plt.subplots(3, 4, figsize=(14, 9), sharex=True, sharey=True)
    for ax, sector in zip(axes.flat, sectors):
        for length, colour in colours.items():
            part = summary.filter((pl.col("sector") == sector) & (pl.col("length") == length)).sort("end_date")
            x = part["end_date"].str.to_date().to_list()  # text dates -> real dates for the axis
            ax.fill_between(x, part["gap_low"], part["gap_high"], color=colour, alpha=0.2, linewidth=0)
            ax.plot(x, part["gap"], color=colour, linewidth=2, label=f"{length} windows")
        ax.axhline(0, color=INK, linewidth=0.8)  # chance level
        ax.set_title(sector, fontsize=10)
        _clean_axes(ax)
        ax.tick_params(axis="x", labelrotation=45, labelsize=8)
    axes.flat[-1].axis("off")  # 11 sectors, 12 panels: hide the last one
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.supylabel("Co-clustering gap (within - cross)")
    fig.suptitle("Sector coherence over time: median and 5-95% band, by window end date")
    fig.tight_layout()
    return fig


def plot_benchmark(timings: pl.DataFrame):
    """Bar chart of the wall-clock time of each setup, with the speedup over the serial run."""
    fig, ax = plt.subplots(figsize=(8, 3.5))
    y = np.arange(timings.height)
    ax.barh(y, timings["seconds"], color=[GREY, GREY, ORANGE, BLUE][: timings.height])
    for yi, seconds, speedup in zip(y, timings["seconds"], timings["speedup"]):
        ax.text(seconds, yi, f"  {seconds:.0f} s  ({speedup:.1f}x)", va="center", fontsize=9)
    ax.set_yticks(y, timings["setup"])
    ax.invert_yaxis()  # first setup on top
    ax.set_xlabel("Seconds for all window runs")
    ax.set_title("Same jobs, four ways to run them")
    _clean_axes(ax)
    fig.tight_layout()
    return fig
