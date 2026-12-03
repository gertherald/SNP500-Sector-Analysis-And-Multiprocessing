"""Clusters vs sectors: where does each sector end up, and which stocks leave it?

1. load_clusters()         cluster of each stock, with company name and sub-industry
2. sector_cluster_counts() how many stocks of each sector sit in each cluster (long table)
3. counts_wide()           the same counts as a sector x cluster crosstab
4. home_clusters()         each sector's home cluster (the one holding most of its stocks)
5. cluster_makeup()        each cluster's main sector and how mixed it is
6. outside_home()          stocks outside their sector's home cluster, and where they went
7. compare_measures()      purity next to the baseline and silhouette results
8. plot_crosstab()         heatmap of the crosstab
"""

import matplotlib.pyplot as plt  # static plots
import numpy as np  # arrays for the heatmap
import polars as pl  # data processing
from matplotlib.colors import LinearSegmentedColormap  # to build our own colour scale

from src import config  # file paths
from src.baseline import BLUE  # same blue as the earlier charts

INK = "#191919"  # dark text


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
def load_clusters() -> pl.DataFrame:
    """Ticker, sector and cluster of each stock, plus company name and sub-industry."""
    clusters = pl.read_parquet(config.CLUSTERS_PATH).select("ticker", "sector", "cluster")
    names = pl.read_parquet(config.SECTORS_PATH).select("ticker", "company", "sub_industry")
    return clusters.join(names, on="ticker", how="left")  # add the names, keep every stock


# ---------------------------------------------------------------------------
# 2. Counts per (sector, cluster)
# ---------------------------------------------------------------------------
def sector_cluster_counts(clusters: pl.DataFrame) -> pl.DataFrame:
    """One row per (sector, cluster) pair that has stocks, with the count and two shares.

    share_of_sector:  of all stocks in this sector, the fraction in this cluster
    share_of_cluster: of all stocks in this cluster, the fraction from this sector
    """
    return (
        clusters.group_by("sector", "cluster")  # every sector-cluster combination
        .agg(pl.len().alias("n"))  # number of stocks in it
        .with_columns(
            # .over("sector"): the sum is taken within each sector, but every row is kept
            (pl.col("n") / pl.col("n").sum().over("sector")).alias("share_of_sector"),
            # same idea, but summed within each cluster
            (pl.col("n") / pl.col("n").sum().over("cluster")).alias("share_of_cluster"),
        )
        .sort("sector", "cluster")
    )


# ---------------------------------------------------------------------------
# 3. Crosstab (wide)
# ---------------------------------------------------------------------------
def counts_wide(counts: pl.DataFrame) -> pl.DataFrame:
    """Sector x cluster table of stock counts: one row per sector, one column per cluster."""
    wide = (
        counts.with_columns(pl.col("cluster").cast(pl.String))  # column names must be text
        .pivot(on="cluster", index="sector", values="n")  # long -> wide
        .fill_null(0)  # a missing pair means no stocks
    )
    cluster_columns = sorted(wide.columns[1:], key=int)  # 0, 1, 2, ..., 10 in number order
    return wide.select("sector", *cluster_columns).sort("sector")


# ---------------------------------------------------------------------------
# 4. Home cluster of each sector
# ---------------------------------------------------------------------------
def home_clusters(counts: pl.DataFrame) -> pl.DataFrame:
    """For each sector: the cluster holding most of its stocks, and how many stocks that is.

    purity     = share of the sector's stocks that are in its home cluster.
                 1.0 means the whole sector sits in one cluster; low means it is spread out.
    home_share = share of the home cluster that belongs to this sector.
                 Low means the home cluster is a big mix of sectors, so a high purity
                 there says little: the sector is together, but not on its own.
    """
    return (
        counts.with_columns(pl.col("n").sum().over("sector").alias("n_stocks"))  # sector size on every row
        .sort("n", "cluster", descending=[True, False])  # biggest count first, ties: lower cluster
        .unique(subset="sector", keep="first", maintain_order=True)  # keep the first row per sector
        .select(
            "sector",
            "n_stocks",
            pl.col("cluster").alias("home_cluster"),
            pl.col("n").alias("n_home"),  # stocks in the home cluster
            pl.col("share_of_sector").alias("purity"),
            pl.col("share_of_cluster").alias("home_share"),
        )
        .sort("purity", descending=True)  # most concentrated sector first
    )


# ---------------------------------------------------------------------------
# 5. What each cluster is made of
# ---------------------------------------------------------------------------
def cluster_makeup(counts: pl.DataFrame) -> pl.DataFrame:
    """For each cluster: its size, its main sector, and that sector's share of the cluster."""
    main = (
        counts.sort("n", "sector", descending=[True, False])  # biggest sector in each cluster first
        .unique(subset="cluster", keep="first", maintain_order=True)  # keep that one row per cluster
        .select(
            "cluster",
            pl.col("sector").alias("main_sector"),
            pl.col("share_of_cluster").alias("main_share"),
        )
    )
    size = counts.group_by("cluster").agg(
        pl.col("n").sum().alias("n_stocks"),  # total stocks in the cluster
        pl.len().alias("n_sectors"),  # number of different sectors in it
    )
    return main.join(size, on="cluster").sort("cluster")


# ---------------------------------------------------------------------------
# 6. Stocks outside their sector's home cluster
# ---------------------------------------------------------------------------
def outside_home(
    clusters: pl.DataFrame, homes: pl.DataFrame, makeup: pl.DataFrame
) -> pl.DataFrame:
    """Stocks that are not in their sector's home cluster, with where they ended up.

    kind = "split":        the cluster they are in is still mostly their own sector
                           (the sector splits into sub-groups).
    kind = "other sector": the cluster is mostly another sector, so the stock
                           moves more like that sector than like its own.
    """
    return (
        clusters.join(homes.select("sector", "home_cluster"), on="sector")  # add each stock's home cluster
        .filter(pl.col("cluster") != pl.col("home_cluster"))  # keep only stocks outside it
        .join(makeup.select("cluster", "main_sector"), on="cluster")  # main sector of where they went
        .with_columns(
            pl.when(pl.col("main_sector") == pl.col("sector"))  # still among their own sector?
            .then(pl.lit("split"))
            .otherwise(pl.lit("other sector"))
            .alias("kind")
        )
        .rename({"main_sector": "moves_with"})  # clearer name for the table
        .select("ticker", "company", "sector", "sub_industry", "cluster", "moves_with", "kind")
        .sort("kind", "sector", "moves_with", "ticker")
    )


# ---------------------------------------------------------------------------
# 7. Compare with the earlier measures
# ---------------------------------------------------------------------------
def compare_measures(
    homes: pl.DataFrame, baseline_summary: pl.DataFrame, sector_silhouette: pl.DataFrame
) -> pl.DataFrame:
    """Purity (this notebook), correlation gap (notebook 02) and silhouette (notebook 03), per sector.

    Each measure also gets a rank (1 = most coherent), so the three orders can be compared.
    """
    table = (
        homes.select("sector", "n_stocks", "purity")
        .join(baseline_summary.select("sector", "gap"), on="sector")  # within minus cross correlation
        .join(sector_silhouette.select("sector", "silhouette"), on="sector")  # silhouette with sector groups
    )
    return table.with_columns(
        # rank("min", descending=True): the highest value gets rank 1
        pl.col("purity").rank("min", descending=True).alias("rank_purity"),
        pl.col("gap").rank("min", descending=True).alias("rank_gap"),
        pl.col("silhouette").rank("min", descending=True).alias("rank_silhouette"),
    ).sort("purity", descending=True)


# ---------------------------------------------------------------------------
# 8. Heatmap
# ---------------------------------------------------------------------------
def plot_crosstab(counts: pl.DataFrame, homes: pl.DataFrame, makeup: pl.DataFrame):
    """Sector x cluster heatmap. Colour = share of the sector's stocks, number = stock count.

    Columns: clusters grouped by their main sector (most concentrated sector first).
    Rows: sectors ordered by where their home cluster sits among the columns,
    so the biggest cell of every row lies roughly on the diagonal.
    """
    # Columns: rank each sector by purity (homes is already sorted that way)
    purity_rank = {sector: i for i, sector in enumerate(homes["sector"])}
    ordered = makeup.with_columns(
        pl.col("main_sector").replace_strict(purity_rank).alias("rank")  # rank of the main sector
    ).sort("rank", "n_stocks", descending=[False, True])  # bigger clusters first within a sector
    cluster_order = ordered["cluster"].to_list()
    col_of = {cluster: j for j, cluster in enumerate(cluster_order)}  # cluster -> column number

    # Rows: by the column of the home cluster, then most concentrated first
    rows = homes.with_columns(
        pl.col("home_cluster").replace_strict(col_of).alias("col")  # column of the home cluster
    ).sort("col", "purity", descending=[False, True])
    sector_order = rows["sector"].to_list()
    row_of = {sector: i for i, sector in enumerate(sector_order)}  # sector name -> row number

    share = np.zeros((len(sector_order), len(cluster_order)))  # colour of every cell
    count = np.zeros_like(share, dtype=int)  # number printed in every cell
    for row in counts.iter_rows(named=True):  # one (sector, cluster) pair at a time
        i, j = row_of[row["sector"]], col_of[row["cluster"]]
        share[i, j] = row["share_of_sector"]
        count[i, j] = row["n"]

    # Sequential colour scale: white (0%) -> blue (100% of the sector)
    cmap = LinearSegmentedColormap.from_list("white_blue", ["#ffffff", BLUE])

    fig, ax = plt.subplots(figsize=(11, 7))
    image = ax.imshow(share, cmap=cmap, vmin=0, vmax=1, aspect="auto")  # draw the cells
    fig.colorbar(image, ax=ax, shrink=0.8, label="Share of the sector's stocks")

    for i in range(share.shape[0]):  # write the count in every non-empty cell
        for j in range(share.shape[1]):
            if count[i, j] > 0:
                colour = "white" if share[i, j] > 0.55 else INK  # readable on dark and light cells
                ax.text(j, i, count[i, j], ha="center", va="center", fontsize=9, color=colour)

    # Column labels: cluster number and its main sector
    column_labels = [f"C{c}: {s}" for c, s in zip(ordered["cluster"], ordered["main_sector"])]
    ax.set_xticks(range(len(cluster_order)), column_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(sector_order)), sector_order, fontsize=9)
    ax.set_xlabel("KMeans cluster (labelled by its main sector)")
    ax.set_title("Where each sector's stocks end up among the 11 clusters")

    # Thin white lines between the cells
    ax.set_xticks(np.arange(-0.5, len(cluster_order)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(sector_order)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)  # hide the small tick marks
    fig.tight_layout()
    return fig
