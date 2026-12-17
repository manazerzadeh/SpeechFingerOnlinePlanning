"""Data loading, trial labelling and statistics for SpeechFingerOnlinePlanning version 1 (SFOP1)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pingouin as pg
from scipy.optimize import curve_fit

repo_root = Path(__file__).resolve().parent

# The data folder is looked up locally first, then on the lab server.
_data_root_candidates = [
    repo_root / "SFOP1",
    Path(r"Y:\data\SpeechFingerOnlinePlanning\raw\SFOP1"),
]
data_root = next((p for p in _data_root_candidates if p.exists()), None)
dat_prefix = "SpeechFingerOnlinePlanning"


# ----------------------------------------------------------------------------
# Experiment design
# ----------------------------------------------------------------------------

seq_length = 8
WINDOW_SIZES = [1, 2, 3, 4, 5, 8]  # 8 = whole sequence visible

# Effector codes used in the .dat files.
EFFECTORS = {0: "speech", 2: "hand"}
EFFECTOR_ORDER = ["speech", "hand"]

# Blocks 1-2 (day 1) are familiarization, one per effector, and are left out of the analysis.
# Each block uses one effector; see TargetFileMaker.ipynb.
FAMILIARIZATION_BLOCKS = [1, 2]
DAY_BLOCKS = {1: range(1, 11), 2: range(11, 19)}

# Subjects left out of every analysis (`load_trials` drops them).
EXCLUDED_SUBJECTS = {
    1: "run with digits 1-5 before the switch to 2-6; 37% of speech trials ended by the experimenter",
}


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def read_dat_file(path) -> pd.DataFrame:
    """Read one subject's .dat file, keeping one run per block (see `keep_session_runs`).

    The experiment writes the header again every time block 1 is run, so header rows inside
    the file are dropped. `cue` is kept as a string.
    """
    raw = pd.read_csv(path, sep="\t", usecols=lambda c: not c.startswith("Unnamed"),
                      index_col=False, dtype=str)
    raw = raw[raw["BN"] != "BN"]
    numeric = raw.columns.drop("cue")
    raw[numeric] = raw[numeric].apply(pd.to_numeric)
    return keep_session_runs(raw.reset_index(drop=True))


def keep_session_runs(trials: pd.DataFrame) -> pd.DataFrame:
    """Keep one run of every block.

    A run is a stretch of consecutive trials of one block (TN counting up from 1). Blocks are run
    in increasing order, so a run of a block that comes after a later block has been run (e.g. a
    test of the speech classifier after the session) is dropped. Of repeated runs of a block, the
    last one is kept.
    """
    new_run = (trials["TN"].diff() != 1) | (trials["BN"].diff() != 0)
    trials = trials.assign(run=new_run.cumsum())
    runs = trials.groupby("run", sort=True)["BN"].first()
    in_order = runs >= runs.cummax()
    kept = runs[in_order].reset_index().groupby("BN")["run"].last()
    return trials[trials["run"].isin(kept)].drop(columns="run").reset_index(drop=True)


def read_subject(sub: int) -> pd.DataFrame:
    if data_root is None:
        raise FileNotFoundError(
            "SFOP1 data folder not found. Put it at Version1/SFOP1 or mount the lab server."
        )
    return read_dat_file(data_root / f"{dat_prefix}_{sub}.dat")


def add_timing(trials: pd.DataFrame) -> pd.DataFrame:
    """Add the timing of each element (press or syllable) and of the transitions between them.

    IPI1..7: inter-onset interval, onset of element i+1 - onset of element i.
    dur1..8: duration, release - press for the hand, offset - onset for speech.
    gap1..7: onset of element i+1 - offset of element i (negative when the next press starts
    before the previous key is released). IPI_i = dur_i + gap_i.
    meanIOI, meanDur, meanGap: means over the 7 transitions (elements 1-7), so
    meanIOI = meanDur + meanGap = (onset 8 - onset 1) / 7.
    Missing onsets or offsets (time 0) give NaN.
    """
    on = {i: trials[f"pressTime{i}"].where(trials[f"pressTime{i}"] > 0) for i in range(1, seq_length + 1)}
    off = {i: trials[f"releaseTime{i}"].where(trials[f"releaseTime{i}"] > 0) for i in range(1, seq_length + 1)}
    timing = pd.DataFrame(index=trials.index)
    for i in range(1, seq_length + 1):
        timing[f"dur{i}"] = off[i] - on[i]
    for i in range(1, seq_length):
        timing[f"IPI{i}"] = on[i + 1] - on[i]
        timing[f"gap{i}"] = on[i + 1] - off[i]
    transitions = range(1, seq_length)
    for name, prefix in [("meanIOI", "IPI"), ("meanDur", "dur"), ("meanGap", "gap")]:
        timing[name] = timing[[f"{prefix}{i}" for i in transitions]].mean(axis=1, skipna=False)
    return pd.concat([trials, timing], axis=1)


def label_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """Drop familiarization blocks and classifier calibration trials; add `effector_name`, `day`,
    `skipped` (speech trial ended by the experimenter; not an error unless also marked with `e`)
    and `effectorBlock` (1, 2, ... = first, second, ... test block of that effector for the subject)."""
    trials = trials[~trials["BN"].isin(FAMILIARIZATION_BLOCKS) & (trials["isCalib"] == 0)].reset_index(drop=True).copy()
    trials["day"] = trials["BN"].map(lambda bn: next(d for d, blocks in DAY_BLOCKS.items() if bn in blocks))
    trials["effector_name"] = pd.Categorical(trials["effector"].map(EFFECTORS), EFFECTOR_ORDER)
    trials["skipped"] = trials["timingError"].astype(int)
    trials["effectorBlock"] = trials.groupby(["SubNum", "effector"])["BN"].rank(method="dense").astype(int)
    return trials


def load_trials(subjects) -> pd.DataFrame:
    """All trials of `subjects` except `EXCLUDED_SUBJECTS`, labelled (see `label_trials`) and with
    timing columns (see `add_timing`)."""
    subjects = [s for s in subjects if s not in EXCLUDED_SUBJECTS]
    return label_trials(add_timing(pd.concat([read_subject(s) for s in subjects], ignore_index=True)))


def correct_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """Trials without an error, not skipped by the experimenter and without a movement before the go cue."""
    return trials[(trials["isError"] == 0) & (trials["skipped"] == 0) & (trials["isCross"] == 0)]


def melt_elements(trials: pd.DataFrame) -> pd.DataFrame:
    """One row per element (press or syllable) of every trial.

    Columns: trial keys, `N` (position 1..8), `cued`, `response`, `onset`, `offset`, `duration`,
    `gap` (to the next onset; NaN for N = 8) and `IOI` (onset of N - onset of N-1; for N = 1 the RT).
    """
    keys = ["SubNum", "BN", "TN", "effector_name", "windowSize", "cue", "isError", "skipped", "RT"]
    rows = []
    for n in range(1, seq_length + 1):
        part = trials[keys].copy()
        part["N"] = n
        part["cued"] = trials[f"press{n}"]
        part["response"] = trials[f"response{n}"]
        part["onset"] = trials[f"pressTime{n}"]
        part["offset"] = trials[f"releaseTime{n}"]
        part["duration"] = trials[f"dur{n}"]
        part["gap"] = trials[f"gap{n}"] if n < seq_length else np.nan
        part["IOI"] = trials["RT"] if n == 1 else trials[f"IPI{n - 1}"]
        rows.append(part)
    return pd.concat(rows, ignore_index=True).sort_values(["SubNum", "BN", "TN", "N"]).reset_index(drop=True)


# ----------------------------------------------------------------------------
# Summaries and statistics
# ----------------------------------------------------------------------------

def error_rates(trials: pd.DataFrame) -> pd.DataFrame:
    """Error rate (%) per subject, effector and window size. Trials ended by the experimenter
    (space) are left out, with or without an `e` mark."""
    scored = trials[trials["skipped"] == 0]
    return (scored.groupby(["SubNum", "effector_name", "windowSize"], observed=True)["isError"]
            .mean().mul(100).rename("errorRate").reset_index())


def median_per_condition(trials: pd.DataFrame, measure: str = "ET") -> pd.DataFrame:
    """Median `measure` of correct trials per subject, effector and window size."""
    return (correct_trials(trials)
            .groupby(["SubNum", "effector_name", "windowSize"], observed=True)[measure]
            .median().reset_index())


def median_per_position(elements: pd.DataFrame, measure: str = "IOI") -> pd.DataFrame:
    """Median `measure` of the elements of correct trials per subject, effector, window size and position."""
    ok = elements[elements["isError"] == 0]
    return (ok.groupby(["SubNum", "effector_name", "windowSize", "N"], observed=True)[measure]
            .median().reset_index())


def horizon_anova(per_condition: pd.DataFrame, measure: str = "ET") -> pd.DataFrame:
    """Repeated-measures ANOVA of `measure` with factors effector and window size."""
    return pg.rm_anova(data=per_condition, dv=measure, within=["effector_name", "windowSize"],
                       subject="SubNum", detailed=True)


def horizon_benefit(per_condition: pd.DataFrame, measure: str = "ET") -> pd.DataFrame:
    """Paired t-tests of successive window sizes (w vs next larger w) within each effector."""
    rows = []
    for eff, df in per_condition.groupby("effector_name", observed=True):
        wide = df.pivot(index="SubNum", columns="windowSize", values=measure)
        sizes = [w for w in WINDOW_SIZES if w in wide.columns]
        for a, b in zip(sizes[:-1], sizes[1:]):
            pair = wide[[a, b]].dropna()
            if len(pair) < 2:
                continue
            res = pg.ttest(pair[a], pair[b], paired=True)
            rows.append({"effector": eff, "comparison": f"{a} vs {b}", "n": len(pair),
                         "mean_diff": (pair[a] - pair[b]).mean(),
                         "T": res["T"].iloc[0], "p": res.filter(regex=r"^p[-_]val$").iloc[0, 0]})
    return pd.DataFrame(rows)


TAU_BOUNDS = (0.05, 20)  # bounds of tau in the horizon fit (digits)


def horizon_curve(w, asymptote, benefit, tau):
    """asymptote + benefit * exp(-(w - 1) / tau).

    asymptote: the value when (practically) the whole sequence is visible.
    benefit: how much slower w = 1 is than the asymptote (the value at w = 1 is asymptote + benefit).
    tau: length constant in digits; every tau more digits visible removes 63% (1 - 1/e) of the
    remaining benefit, so a larger tau means a slower approach to the asymptote.
    """
    return asymptote + benefit * np.exp(-(w - 1) / tau)


def fit_horizon_curve(w, y, criterion: float = 0.95) -> dict:
    """Least-squares fit of `horizon_curve` to values `y` at window sizes `w`.

    Returns asymptote, benefit, tau and the effective horizon: the window size at which `criterion`
    of the total benefit of seeing ahead (w = 1 to w -> infinity) is reached,
    1 + tau * ln(1 / (1 - criterion)). A failed fit gives NaN.
    """
    w, y = np.asarray(w, float), np.asarray(y, float)
    try:
        (a, g, tau), _ = curve_fit(horizon_curve, w, y, p0=[y.min(), y.max() - y.min(), 1.0],
                                   bounds=([0, 0, TAU_BOUNDS[0]], [np.inf, np.inf, TAU_BOUNDS[1]]), maxfev=20000)
        horizon = 1 + tau * np.log(1 / (1 - criterion))
    except RuntimeError:
        a = g = tau = horizon = np.nan
    return {"asymptote": a, "benefit": g, "tau": tau, "effectiveHorizon": horizon}


def effective_horizon(per_condition: pd.DataFrame, measure: str = "MT", criterion: float = 0.95) -> pd.DataFrame:
    """Fit `measure` = asymptote + benefit * exp(-(w - 1) / tau) per subject and effector
    (see `horizon_curve` and `fit_horizon_curve`)."""
    rows = []
    for (sub, eff), df in per_condition.groupby(["SubNum", "effector_name"], observed=True):
        fit = fit_horizon_curve(df["windowSize"], df[measure], criterion)
        rows.append({"SubNum": sub, "effector_name": eff, **fit})
    return pd.DataFrame(rows)


def compare_effectors(fits: pd.DataFrame, params) -> pd.DataFrame:
    """Paired t-test speech vs hand for each fitted parameter in `params`."""
    rows = []
    for param in params:
        wide = fits.pivot(index="SubNum", columns="effector_name", values=param).dropna()
        res = pg.ttest(wide["speech"], wide["hand"], paired=True)
        rows.append({"parameter": param, "n": len(wide), "speech": wide["speech"].mean(),
                     "hand": wide["hand"].mean(), "T": res["T"].iloc[0],
                     "p": res.filter(regex=r"^p[-_]val$").iloc[0, 0], "cohen_d": res["cohen_d"].iloc[0]})
    return pd.DataFrame(rows)


def correlate_effectors(fits: pd.DataFrame, params) -> pd.DataFrame:
    """Across-subject correlation of speech and hand values for each fitted parameter in `params`
    (Pearson r with its 95% CI, and Spearman rho)."""
    rows = []
    for param in params:
        wide = fits.pivot(index="SubNum", columns="effector_name", values=param).dropna()
        pearson = pg.corr(wide["speech"], wide["hand"])
        spearman = pg.corr(wide["speech"], wide["hand"], method="spearman")
        rows.append({"parameter": param, "n": len(wide), "r": pearson["r"].iloc[0],
                     "CI95": pearson.filter(regex=r"^CI95").iloc[0, 0],
                     "p": pearson.filter(regex=r"^p[-_]val$").iloc[0, 0],
                     "rho": spearman["r"].iloc[0], "p_rho": spearman.filter(regex=r"^p[-_]val$").iloc[0, 0]})
    return pd.DataFrame(rows)


def split_half_reliability(trials: pd.DataFrame, params, measure: str = "MT") -> pd.DataFrame:
    """Split-half reliability of the fitted parameters: correct trials of each subject, effector and
    window size are split alternately (1st, 3rd, ... vs 2nd, 4th, ...), the horizon curve is fitted
    to each half, and the two halves are correlated across subjects. `spearman_brown` is the
    reliability expected with all trials: 2r / (1 + r)."""
    ok = correct_trials(trials).copy()
    ok["half"] = ok.groupby(["SubNum", "effector_name", "windowSize"], observed=True).cumcount() % 2
    halves = [effective_horizon(median_per_condition(ok[ok["half"] == h], measure), measure)
              .set_index(["SubNum", "effector_name"]) for h in (0, 1)]
    rows = []
    for eff in EFFECTOR_ORDER:
        for param in params:
            pair = pd.concat([halves[0][param].xs(eff, level="effector_name"),
                              halves[1][param].xs(eff, level="effector_name")], axis=1).dropna()
            r = pair.corr().iloc[0, 1]
            rows.append({"effector": eff, "parameter": param, "n": len(pair), "split_half_r": r,
                         "spearman_brown": 2 * r / (1 + r)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Parameter recovery
# ----------------------------------------------------------------------------

HORIZON_PARAMS = ["asymptote", "benefit", "tau"]


def noise_sources(trials: pd.DataFrame, measure: str = "MT") -> dict:
    """Trial-to-trial noise of every subject and effector, for simulating data like theirs.

    For each (subject, effector): `residuals`, the correct trials' `measure` minus the median of
    their window-size cell, pooled over window sizes; `residuals_by_window`, the same per window
    size; and `n_trials`, the number of correct trials per window size.
    """
    ok = correct_trials(trials).copy()
    cells = ["SubNum", "effector_name", "windowSize"]
    ok["residual"] = ok[measure] - ok.groupby(cells, observed=True)[measure].transform("median")
    sources = {}
    for (sub, eff), df in ok.groupby(["SubNum", "effector_name"], observed=True):
        by_window = {w: d["residual"].to_numpy() for w, d in df.groupby("windowSize")}
        sources[(sub, eff)] = {"residuals": df["residual"].to_numpy(),
                               "residuals_by_window": by_window,
                               "n_trials": {w: len(r) for w, r in by_window.items()}}
    return sources


def simulate_cell_medians(params: dict, source: dict, rng, by_window: bool = False,
                          noise_scale: float = 1.0, n_trials: dict = None) -> pd.DataFrame:
    """Simulate one person's experiment and return the median of each window size.

    Each window size gets `n_trials[w]` trials (default: as many as the noise source had); each trial
    is `horizon_curve(w, **params)` plus a residual drawn with replacement from the source, from all
    its residuals or, with `by_window`, only from that window size's, multiplied by `noise_scale`.
    """
    n_trials = n_trials or source["n_trials"]
    rows = []
    for w, n in n_trials.items():
        pool = source["residuals_by_window"][w] if by_window else source["residuals"]
        sim = horizon_curve(w, **params) + noise_scale * rng.choice(pool, size=n, replace=True)
        rows.append({"windowSize": w, "value": np.median(sim)})
    return pd.DataFrame(rows)


def scenario_trial_counts(source: dict, n_trials=None, trial_scale: float = 1.0) -> dict:
    """Correct trials per window size for a simulated person: `n_trials` for every window size if
    given, otherwise the noise source's counts multiplied by `trial_scale` (rounded)."""
    if n_trials is not None:
        return {w: int(n_trials) for w in source["n_trials"]}
    return {w: max(int(round(n * trial_scale)), 1) for w, n in source["n_trials"].items()}


def parameter_recovery(sources: dict, ranges: dict, n_sim: int = 1000, by_window: bool = False,
                       noise_scale: float = 1.0, n_trials: dict = None, trial_scale: dict = None,
                       split_half: bool = False, seed: int = 0) -> pd.DataFrame:
    """Parameter-recovery sweep for each effector in `ranges`.

    Each of `n_sim` simulated people gets asymptote, benefit and tau drawn independently and
    uniformly from `ranges[effector][param]` = (low, high), and the noise and trial counts of a
    real subject of that effector picked at random. The simulated cell medians are fitted with
    `fit_horizon_curve`, as in the analysis. `noise_scale` multiplies the residuals (1 = as measured).

    Trial counts per window size come from the noise subject unless `n_trials[effector]` gives a fixed
    number of correct trials per window size, or `trial_scale[effector]` multiplies the subject's counts
    (e.g. 2 for two days of data). With `split_half`, the person is also simulated twice more with half
    the trials each (independent draws) and both halves are fitted, giving `<param>_half1` and
    `<param>_half2` for split-half reliability.

    Returns one row per simulated person with the true (`true_<param>`) and recovered (`<param>`)
    values, the subject whose noise was used and the mean number of trials per window size.
    """
    rng = np.random.default_rng(seed)
    n_trials, trial_scale = n_trials or {}, trial_scale or {}
    rows = []
    for eff, eff_ranges in ranges.items():
        subjects = sorted(s for s, e in sources if e == eff)
        for i in range(n_sim):
            true = {p: rng.uniform(*eff_ranges[p]) for p in HORIZON_PARAMS}
            noise_sub = subjects[rng.integers(len(subjects))]
            source = sources[(noise_sub, eff)]
            counts = scenario_trial_counts(source, n_trials.get(eff), trial_scale.get(eff, 1.0))
            medians = simulate_cell_medians(true, source, rng, by_window, noise_scale, counts)
            fit = fit_horizon_curve(medians["windowSize"], medians["value"])
            row = {"effector_name": eff, "sim": i, "noiseSubject": noise_sub,
                   "trialsPerWindow": np.mean(list(counts.values())),
                   **{f"true_{p}": v for p, v in true.items()}, **fit}
            if split_half:
                half = {w: max(n // 2, 1) for w, n in counts.items()}
                for h in (1, 2):
                    m = simulate_cell_medians(true, source, rng, by_window, noise_scale, half)
                    row.update({f"{p}_half{h}": v for p, v in
                                fit_horizon_curve(m["windowSize"], m["value"]).items()})
            rows.append(row)
    return pd.DataFrame(rows)


def simulated_split_half(recovery: pd.DataFrame, params=HORIZON_PARAMS) -> pd.DataFrame:
    """Split-half reliability in a sweep run with `split_half=True`: per effector and parameter, the
    correlation of the two half-data fits across simulated people and its Spearman-Brown value."""
    rows = []
    for eff, df in recovery.groupby("effector_name", sort=False):
        for p in params:
            r = df[f"{p}_half1"].corr(df[f"{p}_half2"])
            rows.append({"effector": eff, "parameter": p, "split_half_r": r, "spearman_brown": 2 * r / (1 + r)})
    return pd.DataFrame(rows)


def recovery_summary(recovery: pd.DataFrame, params=HORIZON_PARAMS) -> pd.DataFrame:
    """Per effector and parameter: Pearson r of true and recovered values; slope and intercept of the
    least-squares line of recovered on true (perfect recovery: slope 1, intercept 0); mean and median
    error (recovered - true); and, for tau, the share of fits that end on one of its bounds."""
    rows = []
    for eff, df in recovery.groupby("effector_name", sort=False):
        on_bound = (df["tau"] <= TAU_BOUNDS[0] + 1e-6) | (df["tau"] >= TAU_BOUNDS[1] - 1e-6)
        for p in params:
            ok = df[[f"true_{p}", p]].dropna()
            err = ok[p] - ok[f"true_{p}"]
            slope, intercept = np.polyfit(ok[f"true_{p}"], ok[p], 1)
            rows.append({"effector": eff, "parameter": p, "r": ok.corr().iloc[0, 1],
                         "slope": slope, "intercept": intercept,
                         "mean_error": err.mean(), "median_error": err.median(),
                         "on_bound_%": 100 * on_bound.mean() if p == "tau" else np.nan})
    return pd.DataFrame(rows)


def recovered_correlations(recovery: pd.DataFrame, params=HORIZON_PARAMS, true: bool = False) -> pd.DataFrame:
    """Correlation matrix of the recovered parameters (or, with `true`, of the true ones) per effector."""
    cols = [f"true_{p}" for p in params] if true else list(params)
    out = {eff: df[cols].dropna().corr().set_axis(params, axis=0).set_axis(params, axis=1)
           for eff, df in recovery.groupby("effector_name", sort=False)}
    return pd.concat(out, names=["effector_name", "parameter"])


def small_sample_correlations(recovery: pd.DataFrame, x: str, y: str, n: int, n_draws: int = 5000,
                              seed: int = 0) -> pd.DataFrame:
    """Distribution of the correlation between recovered `x` and `y` in groups of `n` simulated people
    drawn without replacement, per effector: what an experiment with n subjects would see when the
    true parameters are independent."""
    rng = np.random.default_rng(seed)
    rows = []
    for eff, df in recovery.groupby("effector_name", sort=False):
        vals = df[[x, y]].dropna().to_numpy()
        for _ in range(n_draws):
            pick = vals[rng.choice(len(vals), size=n, replace=False)]
            rows.append({"effector_name": eff, "r": np.corrcoef(pick[:, 0], pick[:, 1])[0, 1]})
    return pd.DataFrame(rows)


def median_standard_errors(trials: pd.DataFrame, measure: str = "MT", n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Bootstrap standard error of the median `measure` of every subject, effector and window-size
    cell (correct trials resampled with replacement), with the cell's number of trials."""
    rng = np.random.default_rng(seed)
    rows = []
    for (sub, eff, w), df in correct_trials(trials).groupby(["SubNum", "effector_name", "windowSize"], observed=True):
        x = df[measure].to_numpy()
        boot = np.median(rng.choice(x, size=(n_boot, len(x)), replace=True), axis=1)
        rows.append({"SubNum": sub, "effector_name": eff, "windowSize": w, "n": len(x), "se_median": boot.std()})
    return pd.DataFrame(rows)


def curve_sensitivity(asymptote: float, benefit: float, tau: float, windows=WINDOW_SIZES) -> pd.DataFrame:
    """How much the horizon curve changes at each window size per unit change of each parameter
    (partial derivatives): the windows that carry information about that parameter."""
    w = np.asarray(windows, float)
    decay = np.exp(-(w - 1) / tau)
    return pd.DataFrame({"asymptote": np.ones_like(w), "benefit": decay,
                         "tau": benefit * (w - 1) / tau ** 2 * decay},
                        index=pd.Index(windows, name="windowSize")).T
