"""
The figures: how the healthy sound changes with shaft speed, ROC curves, AUROC by fault type,
the effect of speed matching, and a spectrogram and average spectrum of a healthy and a faulty recording.

Each figure is sized to fit the paper (one column is 3.4 inches wide) and saved to results/ as a PDF
for the paper and a PNG for quick viewing.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from detectors import auroc
from rammus import band_edges, band_names, freqs, hop, sample_rate, spectrogram

results_dir = Path(__file__).parent / "results"
column = 3.4  # inches, one column of the paper
page = 7.0  # inches, both columns
colors = {"RMS": "tab:gray", "RAMMUS": "tab:blue"}
fault_labels = {
    "bearing ball_fault": "Bearing\nball",
    "bearing cage_fault": "Bearing\ncage",
    "bearing outer_race": "Bearing\nouter race",
    "horizontal-misalignment": "Misaligned\nshaft",
    "imbalance": "Imbalance",
}

# small serif text so the figures match the paper's font
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})


def save(name):
    plt.savefig(results_dir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.savefig(results_dir / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.show()


def plot_speed_dependence(speed, features, healthy):
    # each dot is one recording: the median share of a band (averaged over its clips) against shaft speed
    # the axes zoom in on the healthy recordings, so a few very unusual faulty recordings fall outside
    fig, axes = plt.subplots(1, 2, figsize=(column, 2.0), layout="constrained")
    for ax, band, letter in zip(axes, [0, 4], "ab"):
        ax.scatter(speed[~healthy], features[~healthy, band], s=2, color="tab:red", alpha=0.35,
                   linewidths=0, label="Faulty")
        ax.scatter(speed[healthy], features[healthy, band], s=6, color="black", linewidths=0, label="Healthy")
        low, high = np.min(features[healthy, band]), np.max(features[healthy, band])
        ax.set_ylim(low - 0.6 * (high - low), high + 0.4 * (high - low))
        ax.set_title(f"({letter}) {band_names[band]} band")
        ax.set_xlabel("Shaft speed (Hz)")
    axes[0].set_ylabel("Median share of power")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, markerscale=2)
    save("speed_dependence")


def roc_curve(scores, faulty):
    # slide the cutoff down from the highest score and record both rates at each step
    cutoffs = np.concatenate([[np.inf], np.sort(scores)[::-1]])
    false_alarm_rate = [np.mean(scores[~faulty] >= c) for c in cutoffs]
    detection_rate = [np.mean(scores[faulty] >= c) for c in cutoffs]
    return false_alarm_rate, detection_rate


def plot_roc(curves, faulty):
    plt.figure(figsize=(column, 2.9), layout="constrained")
    for label, scores, color, style in curves:
        x, y = roc_curve(scores, faulty)
        area = auroc(scores[~faulty], scores[faulty])
        plt.plot(x, y, color=color, linestyle=style, linewidth=1.2, label=f"{label} ({area:.2f})")
    plt.plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=0.8, label="Chance (0.50)")
    plt.xlabel("False alarm rate (healthy clips flagged)")
    plt.ylabel("Detection rate (faulty clips flagged)")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.gca().set_aspect("equal")
    plt.legend(loc="lower right")
    save("roc")


def bars_with_range(groups, aurocs, labels):
    # one gray and one blue bar per group: mean AUROC over the random splits, whiskers from lowest to highest
    x = np.arange(len(groups))
    for offset, name in [(-0.2, "RMS"), (0.2, "RAMMUS")]:
        values = [aurocs[name][g] for g in groups]
        mean = np.array([np.mean(v) for v in values])
        low = mean - np.array([np.min(v) for v in values])
        high = np.array([np.max(v) for v in values]) - mean
        plt.bar(x + offset, mean, width=0.38, color=colors[name], yerr=[low, high],
                error_kw={"elinewidth": 0.6, "capsize": 1.5, "capthick": 0.6}, label=name)
        for xi, m, top in zip(x + offset, mean, mean + high):
            plt.text(xi, top + 0.015, f"{m:.2f}", ha="center", fontsize=6)
    plt.axhline(0.5, color="black", linestyle=":", linewidth=0.8, label="Chance", zorder=0)
    plt.xticks(x, labels)
    plt.ylim(0, 1.05)
    plt.ylabel("AUROC")


def plot_auroc_by_fault(aurocs, fault_types):
    plt.figure(figsize=(column, 2.1), layout="constrained")
    bars_with_range(fault_types, aurocs["speed-matched"], [fault_labels[f] for f in fault_types])
    plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save("auroc_by_fault")


def plot_speed_matching(aurocs):
    plt.figure(figsize=(column, 2.1), layout="constrained")
    both = {name: {mode: aurocs[mode][name]["all faults"] for mode in aurocs} for name in ["RMS", "RAMMUS"]}
    bars_with_range(["pooled", "speed-matched"], both,
                    ["Compared with all\nhealthy recordings", "Compared with healthy\nrecordings at similar speed"])
    plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save("speed_matching")


def plot_spectrogram(healthy, faulty, titles, band):
    # first second of each recording; red lines mark the band that RAMMUS flagged
    spectrograms = [10 * np.log10(spectrogram(s[:sample_rate]).T + 1e-12) for s in [healthy, faulty]]
    t = np.arange(spectrograms[0].shape[1]) * hop / sample_rate
    vmin = min(np.percentile(S, 1) for S in spectrograms)
    vmax = max(np.percentile(S, 99.9) for S in spectrograms)

    fig, axes = plt.subplots(1, 2, figsize=(page, 1.85), sharey=True, layout="constrained")
    for ax, S, title in zip(axes, spectrograms, titles):
        image = ax.pcolormesh(t, freqs / 1000, S, shading="auto", vmin=vmin, vmax=vmax, rasterized=True)
        for edge in band_edges[band:band + 2]:
            ax.axhline(min(edge, 12500) / 1000, color="red", linestyle="--", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Frequency (kHz)")
    fig.colorbar(image, ax=axes, label="Power (dB)", pad=0.01)
    save("spectrogram")


def plot_spectrum(healthy, faulty, labels, band):
    # average power spectrum of each 5 s recording, as a share of its total power
    plt.figure(figsize=(column, 1.7), layout="constrained")
    for s, label, color in [(healthy, labels[0], "black"), (faulty, labels[1], "tab:red")]:
        P = np.mean(spectrogram(s), axis=0)
        plt.plot(freqs / 1000, 10 * np.log10(P / np.sum(P)), color=color, linewidth=0.6, label=label)
    plt.axvspan(band_edges[band] / 1000, min(band_edges[band + 1], 12500) / 1000,
                color="tab:blue", alpha=0.1, linewidth=0, label=f"Flagged band")
    for edge in band_edges[1:-1]:
        plt.axvline(edge / 1000, color="gray", linestyle=":", linewidth=0.6)
    plt.xlim(0, 12.5)
    plt.xlabel("Frequency (kHz)")
    plt.ylabel("Share of total power (dB)")
    plt.legend(loc="upper right")
    save("spectrum")
