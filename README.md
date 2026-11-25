# SpeechFingerOnlinePlanning

How far ahead do we plan sequences of finger presses and of spoken digits? On every trial, subjects press (right hand) or say (speech) a random 8-digit sequence (digits 1–5 for the hand, 2–6 for speech). Only the next few digits are visible: with window size *w*, the first *w* digits are shown and each press or syllable onset reveals one more. Comparing performance across window sizes shows how much each effector benefits from seeing ahead, and the timing within the sequence shows how planning and execution overlap.

## Versions

| Folder | Design | Status |
|--------|--------|--------|
| [Version1](Version1/) | Window sizes 1, 2, 3, 4, 5, 8; one effector per block, window sizes mixed within blocks; two days; random sequences that use all five digits, without repeated digits or runs of three. | Setting up. |

The experiment code is in robotcode: `projects/SpeechFingerOnlinePlanning/SFOP1/`.

## Setup

```bash
pip install -r requirements.txt
```

Raw data is not in the repository. Put it in the version's folder (`Version1/SFOP1/`) or mount the lab server (`Y:\data\SpeechFingerOnlinePlanning\raw\`). Run the notebooks from inside their version folder so `import utils` resolves.
