"""
Scoring shared by both detectors.

Splits the healthy recordings into reference, calibration and test sets, scores a clip by how many
standard deviations it is from the healthy reference clips, and computes AUROC.
"""

import numpy as np

neighbours = 8  # how many healthy recordings at the closest shaft speeds to compare a clip with


def split_healthy(healthy_recordings, seed):
    # 60% reference, 20% calibration, 20% test, split by whole recording
    shuffled = np.random.default_rng(seed).permutation(healthy_recordings)
    n_reference = int(0.6 * len(shuffled))
    n_calibration = int(0.2 * len(shuffled))
    reference = shuffled[:n_reference]
    calibration = shuffled[n_reference:n_reference + n_calibration]
    test = shuffled[n_reference + n_calibration:]
    return reference, calibration, test


def z_score(reference, value):
    # How many standard deviations each measurement is from healthy; the biggest one is the score.
    # Also returns which measurement that was, and whether it was above or below healthy.
    mean = np.mean(reference, axis=0)
    std = np.std(reference, axis=0)
    keep = std > 0
    z = (value[keep] - mean[keep]) / std[keep]
    biggest = np.argmax(np.abs(z))
    return np.abs(z[biggest]), np.flatnonzero(keep)[biggest], z[biggest] > 0


def score_clips(values, clips, clip_recording, recording_speed, reference, speed_matched):
    # Score each clip against the healthy reference recordings.
    # Speed-matched only uses the reference recordings closest to the clip's shaft speed,
    # because a healthy machine sounds different at different speeds.
    scores = []
    flagged = []
    above = []
    for i in clips:
        use = reference
        if speed_matched:
            distance = np.abs(recording_speed[reference] - recording_speed[clip_recording[i]])
            use = reference[np.argsort(distance)[:neighbours]]
        score, feature, is_above = z_score(values[np.isin(clip_recording, use)], values[i])
        scores.append(score)
        flagged.append(feature)
        above.append(is_above)
    return np.array(scores), np.array(flagged), np.array(above)


def auroc(healthy_scores, faulty_scores):
    # fraction of (faulty, healthy) pairs where the faulty clip scores higher; ties count half
    higher = faulty_scores[:, None] > healthy_scores[None, :]
    tied = faulty_scores[:, None] == healthy_scores[None, :]
    return np.mean(higher) + 0.5 * np.mean(tied)
