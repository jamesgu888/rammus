"""
Runs the whole RAMMUS experiment.

Loads the MAFAULDA microphone recordings, scores every test clip with the RMS baseline and with RAMMUS
(both compared against all healthy recordings and against healthy recordings at a similar shaft speed),
prints the results, saves them to results/results.txt, and draws the figures used in the paper.
"""

from collections import Counter
from pathlib import Path

import numpy as np

from data import cut_clips, fault_type, imbalance_mass, load_recordings, shaft_speed
from detectors import auroc, score_clips, split_healthy
from rammus import band_names, feature_names
from plots import (plot_auroc_by_fault, plot_roc, plot_spectrogram, plot_spectrum, plot_speed_dependence,
                   plot_speed_matching)

results_dir = Path(__file__).parent / "results"
results_dir.mkdir(exist_ok=True)
seeds = [0, 1, 2, 3, 4]

report = []


def say(text=""):
    print(text)
    report.append(text)


# Load the microphone recordings and cut them into 1 s clips
names, signals = load_recordings()
clip_rms, clip_rammus, clip_recording = cut_clips(signals)
recording_speed = np.array([shaft_speed(n) for n in names])
recording_fault = np.array([fault_type(n) for n in names])
recording_mass = np.array([imbalance_mass(n) for n in names])
clip_fault = recording_fault[clip_recording]
clip_mass = recording_mass[clip_recording]
faulty = clip_fault != "normal"
fault_types = sorted(set(clip_fault[faulty]))
healthy_recordings = np.flatnonzero(recording_fault == "normal")
say(f"{len(names)} recordings ({len(healthy_recordings)} healthy), {len(clip_fault)} clips")


def run(seed):
    # Score the test clips with both detectors, with and without speed matching.
    # Each alarm cutoff is the 95th percentile of the healthy calibration clips' scores.
    reference, calibration, healthy_test = split_healthy(healthy_recordings, seed)
    calibration_clips = np.flatnonzero(np.isin(clip_recording, calibration))
    test_clips = np.flatnonzero(np.isin(clip_recording, healthy_test) | faulty)

    scores = {"pooled": {}, "speed-matched": {}}
    cutoffs = {"pooled": {}, "speed-matched": {}}
    flagged = None
    above = None
    for mode in scores:
        for name, values in [("RMS", clip_rms), ("RAMMUS", clip_rammus)]:
            matched = mode == "speed-matched"
            calibration_scores, _, _ = score_clips(values, calibration_clips, clip_recording, recording_speed,
                                                   reference, matched)
            scores[mode][name], which, is_above = score_clips(values, test_clips, clip_recording, recording_speed,
                                                              reference, matched)
            cutoffs[mode][name] = np.percentile(calibration_scores, 95)
            if matched and name == "RAMMUS":
                flagged = which
                above = is_above
    return test_clips, scores, cutoffs, flagged, above


# Detailed results for the first random split
test_clips, scores, cutoffs, flagged, above = run(seeds[0])
test_faulty = faulty[test_clips]
say(f"Test clips: {np.sum(~test_faulty)} healthy, {np.sum(test_faulty)} faulty")

for mode in scores:
    say(f"\n{mode}")
    for name in ["RMS", "RAMMUS"]:
        s = scores[mode][name]
        alarms = s > cutoffs[mode][name]
        caught = np.mean(alarms[test_faulty])
        false_alarms = np.mean(alarms[~test_faulty])
        # balanced accuracy weighs healthy and faulty clips equally (there are ~100 faulty clips per healthy one)
        balanced = (caught + 1 - false_alarms) / 2
        # how many faults score above every healthy test clip (the left end of the ROC curve)
        caught_without_false_alarms = np.mean(s[test_faulty] > np.max(s[~test_faulty]))
        say(f"  {name:7s} cutoff {cutoffs[mode][name]:.2f}, caught {caught:.0%}, false alarms {false_alarms:.0%}, "
            f"balanced accuracy {balanced:.0%}, AUROC {auroc(s[~test_faulty], s[test_faulty]):.2f}, "
            f"caught with no false alarms {caught_without_false_alarms:.0%}")

say("\nMeasurement that set off speed-matched RAMMUS on the faults it caught:")
caught = test_faulty & (scores["speed-matched"]["RAMMUS"] > cutoffs["speed-matched"]["RAMMUS"])
reasons = Counter((feature_names[f], "above" if a else "below") for f, a in zip(flagged[caught], above[caught]))
for (feature, direction), count in reasons.most_common():
    say(f"  {feature:22s} {direction} healthy  {count}")

say("\nMost common reason for each fault type:")
for fault in fault_types:
    of_type = caught & (clip_fault[test_clips] == fault)
    common = Counter((feature_names[f], "above" if a else "below") for f, a in zip(flagged[of_type], above[of_type]))
    (feature, direction), count = common.most_common(1)[0]
    say(f"  {fault:24s} caught {np.sum(of_type):4d}, most often {feature} {direction} healthy ({count})")

# AUROC over several random splits, overall, for each fault type, and for bearing faults by added mass
bearing_faults = [f for f in fault_types if f.startswith("bearing")]
masses = ["0g", "6g", "20g", "35g"]
aurocs = {mode: {name: {} for name in ["RMS", "RAMMUS"]} for mode in ["pooled", "speed-matched"]}
by_mass = {name: {} for name in ["RMS", "RAMMUS"]}
for seed in seeds:
    seed_test, seed_scores, _, _, _ = run(seed)
    seed_faulty = faulty[seed_test]
    for mode in seed_scores:
        for name in seed_scores[mode]:
            s = seed_scores[mode][name]
            aurocs[mode][name].setdefault("all faults", []).append(auroc(s[~seed_faulty], s[seed_faulty]))
            for fault in fault_types:
                of_type = clip_fault[seed_test] == fault
                aurocs[mode][name].setdefault(fault, []).append(auroc(s[~seed_faulty], s[of_type]))
    for name in by_mass:
        s = seed_scores["speed-matched"][name]
        for fault in bearing_faults:
            for mass in masses:
                of_type = (clip_fault[seed_test] == fault) & (clip_mass[seed_test] == mass)
                by_mass[name].setdefault((fault, mass), []).append(auroc(s[~seed_faulty], s[of_type]))

say(f"\nAUROC over {len(seeds)} random splits, mean [min, max]")
for mode in aurocs:
    say(f"  {mode}")
    for fault in ["all faults"] + fault_types:
        row = f"    {fault:24s}"
        for name in ["RMS", "RAMMUS"]:
            a = aurocs[mode][name][fault]
            row += f"  {name} {np.mean(a):.2f} [{np.min(a):.2f}, {np.max(a):.2f}]"
        say(row)

# The bearing fault recordings also have 0 to 35 g added to the rotor, so check each mass separately
say(f"\nBearing faults by mass added to the rotor, speed-matched AUROC (mean of {len(seeds)} splits)")
say(f"    {'':31s}" + "".join(f"{mass:>6s}" for mass in masses))
for fault in bearing_faults:
    for name in ["RMS", "RAMMUS"]:
        say(f"    {fault:24s} {name:6s}" + "".join(f"{np.mean(by_mass[name][(fault, m)]):6.2f}" for m in masses))

# A healthy recording next to a bearing outer race fault at about the same shaft speed
healthy = min(healthy_recordings, key=lambda r: abs(recording_speed[r] - 40))
outer_race = np.flatnonzero((recording_fault == "bearing outer_race") & (recording_mass == "0g"))
fault = min(outer_race, key=lambda r: abs(recording_speed[r] - recording_speed[healthy]))
fault_clips = np.flatnonzero(clip_recording[test_clips] == fault)
band = flagged[fault_clips[0]] % len(band_names)
say(f"\nExample: healthy at {recording_speed[healthy]:.1f} Hz, outer race fault (0 g) at {recording_speed[fault]:.1f} Hz")
for i in fault_clips:
    say(f"  clip score {scores['speed-matched']['RAMMUS'][i]:.2f}, from {feature_names[flagged[i]]} "
        f"{'above' if above[i] else 'below'} healthy")

(results_dir / "results.txt").write_text("\n".join(report) + "\n")

# Figures
recording_rammus = np.array([clip_rammus[clip_recording == r].mean(axis=0) for r in range(len(names))])
plot_speed_dependence(recording_speed, recording_rammus, recording_fault == "normal")
plot_roc([
    ("RAMMUS, speed-matched", scores["speed-matched"]["RAMMUS"], "tab:blue", "-"),
    ("RMS, speed-matched", scores["speed-matched"]["RMS"], "tab:gray", "-"),
    ("RAMMUS, pooled", scores["pooled"]["RAMMUS"], "tab:blue", "--"),
    ("RMS, pooled", scores["pooled"]["RMS"], "tab:gray", "--"),
], test_faulty)
plot_auroc_by_fault(aurocs, fault_types)
plot_speed_matching(aurocs)

titles = [f"(a) Healthy, shaft at {recording_speed[healthy]:.1f} Hz",
          f"(b) Bearing outer race fault, shaft at {recording_speed[fault]:.1f} Hz"]
plot_spectrogram(signals[healthy].astype(float), signals[fault].astype(float), titles, band)
plot_spectrum(signals[healthy].astype(float), signals[fault].astype(float), ["Healthy", "Outer race fault"], band)
