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


def horizon_curve(w, asymptote, benefit, tau):
    """asymptote + benefit * exp(-(w - 1) / tau).

    asymptote: the value when (practically) the whole sequence is visible.
    benefit: how much slower w = 1 is than the asymptote (the value at w = 1 is asymptote + benefit).
    tau: length constant in digits; every tau more digits visible removes 63% (1 - 1/e) of the
    remaining benefit, so a larger tau means a slower approach to the asymptote.
    """
    return asymptote + benefit * np.exp(-(w - 1) / tau)


def effective_horizon(per_condition: pd.DataFrame, measure: str = "MT", criterion: float = 0.95) -> pd.DataFrame:
    """Fit `measure` = asymptote + benefit * exp(-(w - 1) / tau) per subject and effector (see `horizon_curve`).

    The effective horizon is the window size at which `criterion` of the total benefit of seeing
    ahead (w = 1 to w -> infinity) is reached: 1 + tau * ln(1 / (1 - criterion)). Fits that fail
    give NaN.
    """
    rows = []
    for (sub, eff), df in per_condition.groupby(["SubNum", "effector_name"], observed=True):
        w, y = df["windowSize"].to_numpy(float), df[measure].to_numpy(float)
        try:
            (a, g, tau), _ = curve_fit(horizon_curve, w, y, p0=[y.min(), y.max() - y.min(), 1.0],
                                       bounds=([0, 0, 0.05], [np.inf, np.inf, 20]), maxfev=20000)
            horizon = 1 + tau * np.log(1 / (1 - criterion))
        except RuntimeError:
            a = g = tau = horizon = np.nan
        rows.append({"SubNum": sub, "effector_name": eff, "asymptote": a, "benefit": g, "tau": tau,
                     "effectiveHorizon": horizon})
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
