# Version 1 (SFOP1)

## Design

Every trial is a new random 8-digit sequence that uses all five digits, with no repeated digit (e.g. `22`) and no run of three (e.g. `234`, `432`), produced with the right hand (`#`) or spoken (`$`). Digits are 2–6, because a syllable onset is easier to classify when the digit starts with a consonant (all of 2–6, but not 1); for the hand, 2 = thumb … 6 = little finger.

1. Preview (1600 ms): the effector symbol and the first *w* digits are shown, the rest as `*`.
2. Go tone. Each press or syllable onset reveals the next digit, so *w* digits ahead stay visible.
3. The trial ends when all fingers are released after the last press, or at the offset of the last syllable. Speech trials have no time limit; the experimenter can end one with space.

Window sizes: 1, 2, 3, 4, 5, 8 (8 = whole sequence visible), mixed within each block. Each block uses one effector, and blocks alternate between effectors. Odd subjects start day 1 with speech and even subjects with the hand; day 2 starts with the other effector.

| Blocks | Day | Content | Trials per block |
|--------|-----|---------|------------------|
| 1–2 | 1 | familiarization, one per effector (excluded from analysis) | 6 |
| 3–10 | 1 | test, alternating effectors | 36: 6 window sizes × 6 |
| 11–18 | 2 | test, alternating effectors | 36 |

Every speech block starts with 1 classifier calibration trial (`isCalib` = 1), which is excluded from analysis. Over both days each subject has 48 test trials per effector × window size.

Effector codes in the `.dat` files: 0 = speech, 2 = right hand. Speech onsets and offsets come online from the speech classifier (see `ClassifierProtocol.md` in the robotcode project).

## Files

| File | Purpose |
|------|---------|
| `TargetFileMaker.ipynb` | Builds the `.tgt` target files into `TargetFiles/` and estimates session length and usable trials |
| `Analysis.ipynb` | Error rates, ET/RT/MT by window size and effector, effective horizon per effector, inter-onset intervals and durations by position |
| `ParameterRecovery.ipynb` | Parameter recovery of the effective-horizon fit: simulated people with independent true asymptote, benefit and τ, real subjects' noise and trial counts; true vs recovered values and correlations the fit creates between parameters |
| `utils.py` | Data loading, trial labelling, summaries, statistics, the effective-horizon fit and the parameter-recovery simulation |
| `plotting.py` | Figure style and plotting functions |

`SFOP1/` (raw data), `TargetFiles/` and `Figs/` are gitignored. Re-running `TargetFileMaker.ipynb` regenerates the same target files (one fixed seed per subject).

## Data notes

- `utils.read_dat_file` keeps one run per block: the last run of a re-run block, and no runs recorded after a later block (e.g. classifier tests after the session). The header line that the experiment writes again on every run of block 1 is dropped.
- Subject 1 is excluded from all analyses (`utils.EXCLUDED_SUBJECTS`): run with digits 1–5 before the switch to 2–6, and 37% of speech trials ended by the experimenter.
- In the `.dat` files `pressTime` is the press or syllable onset and `releaseTime` the release or syllable offset, in ms from cue onset. `utils.add_timing` adds `IPI1..7` (onset to onset), `dur1..8` (onset to offset) and `gap1..7` (offset to next onset), so IPI = dur + gap; `meanIOI`, `meanDur` and `meanGap` are their means over the 7 transitions.
- `RT` is from the go tone to the first press / onset; `ET = RT + MT` ends at the last release / offset.  MT = 7 · `meanIOI` + duration of the last element.
- Speech trials ended by the experimenter have `timingError = 1` (`skipped` in `utils`). Their ET is the experimenter's keypress, so timing analyses and error rates leave them out (also when marked with `e`).
- Timing analyses use correct trials (`isError = 0`, not skipped, no movement before the go tone), median per subject and condition.
- Speech onsets and offsets come from the classifier in 20 ms steps (its frame length), so speech durations and gaps are multiples of 20 ms; hand times are sampled every 5 ms.
- Effective horizon: per subject and effector, median MT against window size is fitted by least squares with asymptote + benefit · exp(−(w − 1) / τ) (benefit = MT(1) − asymptote; τ = length constant in digits); the effective horizon is the window size where 95% of the benefit is reached, 1 + τ · ln 20.
- ET across blocks is plotted by each subject's 1st–4th test block of each effector, since effector order differs between odd and even subjects.
