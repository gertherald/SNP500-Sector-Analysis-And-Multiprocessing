"""The code that runs inside each bootstrap run, kept in a small module on purpose.

Every worker process starts a fresh Python and imports this file (macOS starts
processes with "spawn"). Importing plotting or data libraries in every process would
cost seconds, so this module only imports what one run needs: numpy and scikit-learn.
"""

import numpy as np  # arrays
from sklearn.cluster import KMeans  # k-means clustering
from sklearn.decomposition import PCA  # principal component analysis
from threadpoolctl import threadpool_limits  # cap the threads numpy / scikit-learn may use

N_CLUSTERS = 11  # same values as src/config.py (copied so workers need not import it)
KMEANS_N_INIT = 10


def one_run(returns: np.ndarray, n_components: int, seed: int) -> np.ndarray:
    """Resample the days with replacement, then cluster the stocks. Returns one cluster per stock.

    Whole days (columns) are drawn, so on every drawn day all stocks keep that day's
    returns together: co-movement is kept, only the set of days changes.
    Same steps as notebook 03: standardise each stock, PCA, KMeans.
    """
    rng = np.random.default_rng(seed)  # own random generator for this run
    n_days = returns.shape[1]
    days = rng.integers(0, n_days, size=n_days)  # n_days column numbers, repeats allowed
    sample = returns[:, days]  # the resampled stocks x days matrix
    z = (sample - sample.mean(axis=1, keepdims=True)) / sample.std(axis=1, keepdims=True)  # mean 0, std 1 per stock
    scores = PCA(n_components=n_components, svd_solver="full").fit_transform(z)  # exact PCA
    model = KMeans(n_clusters=N_CLUSTERS, n_init=KMEANS_N_INIT, random_state=seed)
    return model.fit_predict(scores)  # cluster number per stock


# --- Running window jobs ----------------------------------------------------
_RETURNS = None  # the returns matrix, set once in every worker process


def init_worker(returns: np.ndarray):
    """Runs once when a worker process starts: keep the returns so jobs don't resend them."""
    global _RETURNS
    _RETURNS = returns


def _run_job(job: dict, threads: int | None) -> np.ndarray:
    """One window job: cut out the window's days, then one bootstrap run on them."""
    window_returns = _RETURNS[:, job["start"] : job["end"]]  # only this window's days
    if threads is None:  # no limit: numpy / scikit-learn may use all cores
        return one_run(window_returns, job["n_components"], job["seed"])
    with threadpool_limits(limits=threads):  # cap the threads inside this process
        return one_run(window_returns, job["n_components"], job["seed"])


def run_job_one_thread(job: dict) -> np.ndarray:
    """One job, limited to 1 thread."""
    return _run_job(job, threads=1)


def run_job_all_threads(job: dict) -> np.ndarray:
    """One job, numpy / scikit-learn free to use every core."""
    return _run_job(job, threads=None)
