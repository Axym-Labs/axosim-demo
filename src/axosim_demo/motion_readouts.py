"""Which readout of the simulated circuit carries optic-flow direction across natural photographs?

The scored experiment (``natural_geometry``) reads the soma voltage of T4/T5 cells averaged over the
last 120 ms. This module compares other readouts of the same trials without touching the protocol:

* ``record``: the 60 scored photographs x 12 directions, sampled at every 4 ms stimulus frame: the
  normalized soma voltage of every cell of 20 types, and per type the spatial mean and standard
  deviation of the spike probability and of every hidden component (GRU state and filter traces);
* ``edge-cells``: the direction selectivity of every T4/T5 cell under the moving-edge protocol;
* ``select``: candidate readouts compared by the six-fold grouped cross-validation on the 48
  development photographs only (the selection rule of ``natural_geometry``);
* ``score``: one readout scored on the 12 final photographs with the article's decoder, image
  bootstrap, permutation test and learned ten-dimensional subspace.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

TYPES = ("T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d",
         "Mi1", "Tm3", "Mi4", "Mi9", "Tm1", "Tm2", "Tm4", "Tm9",
         "CT1(M10)", "CT1(Lo1)", "L1", "L2")
CELL_SETS = {"t4t5": list(range(8)), "upstream": list(range(8, 16)), "t4t5_upstream": list(range(16)),
             "all": list(range(20))}
SAMPLE_MS = 4
WINDOWS = {  # stimulus-frame indices (4 ms each): 20 gray frames, then 60 motion frames
    "final120": (50, 80), "motion": (20, 80), "early": (20, 50), "late_gray": (10, 20)}


def _network_and_runtime(contract, device):
    from .vision_medium import AxoSimMediumFlyVis

    vision = json.loads(Path(contract["vision_config"]).read_text())
    scored = json.loads(Path(contract["scored_summary"]).read_text())
    os.environ["FLYVIS_ROOT_DIR"] = str(Path(contract["flyvis_root"]).resolve())
    from flyvis import results_dir
    from flyvis.network import NetworkView

    network = NetworkView(results_dir / vision["flyvis_network"]).init_network("best")
    selected = scored["selected"]
    runtime = AxoSimMediumFlyVis(network, checkpoint=contract["checkpoint"], cell=selected["cell"],
                                 edge_event_gain=selected["edge_event_gain"], device=device)
    return network, runtime, vision


def _type_index(network, names):
    return np.stack([np.asarray(getattr(network.connectome.nodes.layer_index, name)[:]) for name in names])


@torch.no_grad()
def record(*, config, output, device="cuda"):
    from .natural_geometry import _load_rgb_and_stats, _motion_stimulus
    from .natural_manifold import _retinal_coordinates
    from .vision_medium import _resample

    contract = json.loads(Path(config).read_text())
    network, runtime, vision = _network_and_runtime(contract, device)
    _, _, retinal_x, retinal_y = _retinal_coordinates(network)
    index = torch.as_tensor(_type_index(network, TYPES), device=runtime.device)  # (types, 721)
    flat = index.flatten()
    cfg = contract["stimulus"]
    angles = np.asarray(cfg["directions_degrees"], np.float32)
    manifest = json.loads((Path(contract["output_root"]) / "manifest.json").read_text())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    rows = [(i, r) for i, r in enumerate(manifest["rows"]) if r["evaluation_split"] != "display-only"]
    for count, (number, row) in enumerate(rows):
        part = output / f"{number:04d}.npz"
        if part.exists():
            continue
        _, luminance, _ = _load_rgb_and_stats(row["path"], int(cfg["image_size_pixels"]))
        stimuli = np.stack([_motion_stimulus(luminance, retinal_x, retinal_y, float(a), cfg) for a in angles])
        resampled, _ = _resample(stimuli, float(cfg["dt_seconds"]), 0.001)
        stim = torch.as_tensor(resampled, device=runtime.device)
        batch, steps = stim.shape[0], stim.shape[1]
        samples = (steps - 1) // SAMPLE_MS + 1
        types, cells = index.shape
        volt = torch.empty(samples, types * cells, batch, dtype=torch.float16, device=runtime.device)
        spike = torch.empty(samples, 2, types, batch, device=runtime.device)
        hidden = torch.empty(samples, 2, types, batch, runtime.core.model.config.width + runtime.core.filter_size,
                             device=runtime.device)
        state = runtime.initial_recurrent_state(batch)
        for step in range(steps):
            state = runtime.advance_ms(stim[:, step], state, return_spike=True)
            if step % SAMPLE_MS:
                continue
            k = step // SAMPLE_MS
            volt[k] = state["activity"].index_select(0, flat).half()
            probability = torch.sigmoid(state["spike_logit"].index_select(0, flat)).view(types, cells, batch)
            spike[k, 0], spike[k, 1] = probability.mean(1), probability.std(1)
            n = state["activity"].shape[0]
            values = torch.cat((state["hidden"][0][0].view(n, batch, -1), state["traces"].view(n, batch, -1)), -1)
            values = values.index_select(0, flat).view(types, cells, batch, -1)
            hidden[k, 0], hidden[k, 1] = values.mean(1), values.std(1)
        np.savez_compressed(
            part,
            volt=volt.view(samples, types, cells, batch).permute(3, 0, 1, 2).cpu().numpy(),
            spike=spike.permute(3, 0, 1, 2).cpu().numpy().astype(np.float32),
            hidden=hidden.permute(3, 0, 1, 2, 4).cpu().numpy().astype(np.float16),
            direction_degrees=angles, split=row["evaluation_split"], image_number=number)
        print(f"recorded {number} ({row['evaluation_split']}) [{count + 1}/{len(rows)}] "
              f"{time.monotonic() - started:.0f} s", flush=True)
    (output / "record.json").write_text(json.dumps({
        "types": TYPES, "sample_ms": SAMPLE_MS, "photographs": len(rows),
        "volt": "normalized soma voltage (V_mV + 67.7) / 10 of every cell, (direction, sample, type, column)",
        "spike": "spike probability, spatial mean and std per type, (direction, sample, [mean, std], type)",
        "hidden": "GRU state and filter traces, spatial mean and std per type, (direction, sample, [mean, std], type, component)",
    }, indent=2) + "\n")


@torch.no_grad()
def edge_cells(*, config, output, device="cuda"):
    """Per-cell direction selectivity of T4 (ON edges) and T5 (OFF edges) cells under moving edges."""
    from .vision_axosim import _dataset

    contract = json.loads(Path(config).read_text())
    network, runtime, vision = _network_and_runtime(contract, device)
    from flyvis import results_dir
    from flyvis.network import NetworkView

    view = NetworkView(results_dir / vision["flyvis_network"])
    protocol = vision["protocol"]
    dataset = _dataset(vision, protocol["angles_deg"])
    reference = view.moving_edge_responses(dataset)
    stimuli = reference.stimulus.values[:, :, 0, :]
    angles = reference.angle.values.astype(float)
    intensity = reference.intensity.values
    times = reference.time.values
    index = _type_index(network, TYPES[:8])
    _, responses = runtime.run_batch(stimuli, source_dt=protocol["source_dt_seconds"],
                                     record_index=index.flatten(), chunk=12)
    responses = responses.reshape(len(stimuli), len(times), 8, -1)
    baseline = responses[:, (times >= -0.5) & (times < 0)].mean(1)
    peak = np.clip(responses[:, times >= 0].max(1) - baseline, 0, None)  # (sample, type, column)
    dsi = np.empty(peak.shape[1:])
    preferred = np.empty(peak.shape[1:])
    for t in range(8):
        polarity = 1 if TYPES[t].startswith("T4") else 0
        mask = intensity == polarity
        theta = np.deg2rad(angles[mask])[:, None]
        values = peak[mask, t]
        vector = (values * np.exp(1j * theta)).sum(0)
        dsi[t] = np.abs(vector) / np.maximum(values.sum(0), 1e-12)
        preferred[t] = np.rad2deg(np.angle(vector)) % 360
    # ON/OFF preference: (ON - OFF) / (ON + OFF) of the peak response summed over directions.
    on, off = peak[intensity == 1].sum(0), peak[intensity == 0].sum(0)
    on_off = (on - off) / np.maximum(on + off, 1e-12)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "edge-cells.npz", dsi=dsi, preferred_degrees=preferred, on_off=on_off,
                        peak=peak, angles=angles, intensity=intensity, types=np.asarray(TYPES[:8]))
    summary = {t: {"median_dsi": float(np.median(dsi[i])), "p90_dsi": float(np.percentile(dsi[i], 90)),
                   "median_on_off_index": float(np.median(on_off[i])),
                   "fraction_on_preferring": float(np.mean(on_off[i] > 0)),
                   "circular_mean_preferred_degrees": float(np.rad2deg(np.angle(
                       (dsi[i] * np.exp(1j * np.deg2rad(preferred[i]))).sum())) % 360)}
               for i, t in enumerate(TYPES[:8])}
    (output / "edge-cells.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


@torch.no_grad()
def held(*, config, output, device="cuda", seconds=1.5, gray_seconds=0.08, batch=12):
    """Hold each scored photograph still on the retina and record every type's mean voltage per ms."""
    from .natural_geometry import _load_rgb_and_stats, _motion_stimulus
    from .natural_manifold import _retinal_coordinates

    contract = json.loads(Path(config).read_text())
    network, runtime, _ = _network_and_runtime(contract, device)
    _, _, retinal_x, retinal_y = _retinal_coordinates(network)
    index = torch.as_tensor(_type_index(network, TYPES), device=runtime.device)
    cfg = dict(contract["stimulus"], travel_pixels=0.0, motion_frames=2, gray_frames=1)
    manifest = json.loads((Path(contract["output_root"]) / "manifest.json").read_text())
    rows = [(i, r) for i, r in enumerate(manifest["rows"]) if r["evaluation_split"] != "display-only"]
    frames, stats = [], []
    for _, row in rows:
        _, luminance, stat = _load_rgb_and_stats(row["path"], int(cfg["image_size_pixels"]))
        frames.append(_motion_stimulus(luminance, retinal_x, retinal_y, 0.0, cfg)[-1])
        stats.append(stat)
    frames = torch.as_tensor(np.stack(frames), dtype=torch.float32, device=runtime.device)
    gray = torch.full((721,), float(cfg["gray_level"]), device=runtime.device)
    steps, onset = round(seconds * 1000), round(gray_seconds * 1000)
    course = np.empty((len(rows), steps, len(TYPES)), np.float32)
    for first in range(0, len(rows), batch):
        chunk = frames[first:first + batch]
        state = runtime.initial_recurrent_state(len(chunk))
        for step in range(steps):
            stimulus = gray.expand(len(chunk), -1) if step < onset else chunk
            state = runtime.advance_ms(stimulus, state)
            values = state["activity"].index_select(0, index.flatten()).view(len(TYPES), -1, len(chunk))
            course[first:first + len(chunk), step] = values.mean(1).T.cpu().numpy()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "held.npz", course=course, image=np.asarray([i for i, _ in rows]),
                        split=np.asarray([r["evaluation_split"] for _, r in rows]), statistics=np.stack(stats),
                        onset_ms=onset, types=np.asarray(TYPES))
    print("held courses", course.shape)


def held_summary(*, output, window_ms=(420, 1420), minimum_hz=5.0):
    """Oscillation of each type's mean voltage under held photographs, and its figure."""
    from .goodfire_tikz import _axis, _compile, _escape, _number

    data = np.load(Path(output) / "held.npz")
    course, types = data["course"] * 10.0, [str(t) for t in data["types"]]
    onset = int(data["onset_ms"])
    window = course[:, onset + window_ms[0]: onset + window_ms[1]]
    window = window - window.mean(1, keepdims=True)
    frequency = np.fft.rfftfreq(window.shape[1], 0.001)
    power = np.abs(np.fft.rfft(window, axis=1)) ** 2
    band = frequency >= minimum_hz
    peak = frequency[band][power[:, band].argmax(1)]  # (photographs, types)
    amplitude = window.std(1)  # mV, standard deviation of the type-mean voltage
    rows = {t: {"median_peak_hz": float(np.median(peak[:, j])),
                "peak_hz_range": [float(peak[:, j].min()), float(peak[:, j].max())],
                "median_amplitude_mv": float(np.median(amplitude[:, j])),
                "amplitude_mv_10_90": [float(np.quantile(amplitude[:, j], .1)), float(np.quantile(amplitude[:, j], .9))]}
            for j, t in enumerate(types)}
    report = {"object": "standard deviation and peak frequency of each type's mean voltage, 0.42-1.42 s after a photograph appears and stays still",
              "photographs": int(len(course)), "types": rows}
    (Path(output) / "held-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    order = sorted(types, key=lambda t: -rows[t]["median_amplitude_mv"])
    ymax = max(r["amplitude_mv_10_90"][1] for r in rows.values()) * 1.1
    fast = [t for t in order if rows[t]["median_peak_hz"] > 24]
    plots = []
    for group, colour in ((fast, "Axym"), ([t for t in order if t not in fast], "AxymLight")):
        coordinates = " ".join(f"({order.index(t)},{_number(rows[t]['median_amplitude_mv'])})" for t in group)
        plots.append(rf"\addplot[ybar,area legend,bar width=14bp,fill={colour},draw=none] coordinates {{{coordinates}}};")
        for t in group:
            low, high = rows[t]["amplitude_mv_10_90"]
            plots.append(rf"\addplot[forget plot,color=Ink,line width=.7pt] coordinates {{({order.index(t)},{_number(low)}) ({order.index(t)},{_number(high)})}};")
    body = "\n".join([
        r"\definecolor{Axym}{HTML}{3F007D}", r"\definecolor{AxymLight}{HTML}{9E9AC8}",
        r"\fill[white] (0,0) rectangle (1600,560);",
        _axis(110, 120, 1440, 380,
              rf"xmin=-.7,xmax={len(order) - .3},ymin=0,ymax={_number(ymax)},ylabel={{Oscillation of the type-mean voltage (mV)}},"
              r"xtick={" + ",".join(str(i) for i in range(len(order))) + r"},xticklabels={" + ",".join(_escape(t) for t in order)
              + r"},x tick label style={rotate=45,anchor=east,font=\sffamily\fontsize{8}{10}\selectfont},"
              r"legend style={draw=none,fill=none,legend columns=2,font=\sffamily\fontsize{9}{11}\selectfont,at={(.5,1.04)},anchor=south},"
              r"legend entries={about 28 Hz,about 20 Hz},",
              "\n".join(plots)),
    ])
    figures = Path(output) / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    path = _compile(figures, "held-oscillation-by-type.png", 1600, 560, body)
    print(json.dumps({t: (round(rows[t]["median_amplitude_mv"], 3), rows[t]["median_peak_hz"]) for t in order}))
    return path


def _load(output, splits):
    """Every recorded trial of the given splits, stacked: trial-major, direction-minor."""
    parts = {key: [] for key in ("volt", "spike", "hidden", "direction", "image", "split")}
    for path in sorted(Path(output).glob("[0-9][0-9][0-9][0-9].npz")):
        with np.load(path) as data:
            if str(data["split"]) not in splits:
                continue
            count = len(data["direction_degrees"])
            parts["volt"].append(data["volt"].astype(np.float32))
            parts["spike"].append(data["spike"])
            parts["hidden"].append(data["hidden"].astype(np.float32))
            parts["direction"].append(data["direction_degrees"])
            parts["image"].append(np.full(count, int(data["image_number"])))
            parts["split"].append(np.full(count, str(data["split"])))
    return {key: np.concatenate(values) for key, values in parts.items()}


def _center(values, image):
    out = values.astype(np.float64).copy()
    for i in np.unique(image):
        out[image == i] -= out[image == i].mean(0)
    return out


def _features(data, name, edge=None):
    """Feature matrix (trials, features) of one candidate readout; centered within photograph."""
    read, cells, window = name.split("|")
    sel = CELL_SETS[cells]
    image = data["image"]
    volt = data["volt"]  # (trials, samples, types, columns)
    if window == "timecourse":
        bins = [(a, a + 10) for a in range(20, 80, 10)]
    else:
        bins = [WINDOWS[window]]
    blocks = []
    for a, b in bins:
        v = volt[:, a:b][:, :, sel].mean(1)  # (trials, types, cols), time-averaged per cell
        if read == "volt":
            c = _center(v.reshape(len(v), -1), image).reshape(v.shape)
            blocks += [c.mean(2), c.std(2)]
        elif read == "volt_mean":
            c = _center(v.reshape(len(v), -1), image).reshape(v.shape)
            blocks += [c.mean(2)]
        elif read == "volt_cellnorm":  # each cell scaled by its spread over the 12 directions of a photograph
            c = _center(v.reshape(len(v), -1), image).reshape(v.shape)
            scale = np.empty_like(c)
            for i in np.unique(image):
                scale[image == i] = c[image == i].std(0, keepdims=True)
            c = c / np.maximum(scale, 1e-3)
            blocks += [c.mean(2), c.std(2)]
        elif read == "popvector":  # cells vote with their moving-edge preferred direction
            c = _center(v.reshape(len(v), -1), image).reshape(v.shape)
            theta = np.deg2rad(edge["preferred_degrees"])[[s for s in sel if s < 8]]
            weight = edge["dsi"][[s for s in sel if s < 8]]
            c = c[:, : len(theta)]
            blocks += [(c * weight * np.cos(theta)).mean(2), (c * weight * np.sin(theta)).mean(2)]
        elif read == "topds":  # the most direction-selective fifth of each type's cells
            c = _center(v.reshape(len(v), -1), image).reshape(v.shape)
            columns = [edge["dsi"][s] >= np.percentile(edge["dsi"][s], 80) for s in sel if s < 8]
            blocks += [np.stack([c[:, j, m].mean(1) for j, m in enumerate(columns)], 1),
                       np.stack([c[:, j, m].std(1) for j, m in enumerate(columns)], 1)]
        elif read == "hidden":
            h = data["hidden"][:, a:b, 0][:, :, sel].mean(1)
            blocks += [_center(h.reshape(len(h), -1), image)]
        elif read == "hidden_meanstd":
            h = data["hidden"][:, a:b][:, :, :, sel].mean(1)
            blocks += [_center(h.reshape(len(h), -1), image)]
        elif read == "spike":
            p = data["spike"][:, a:b][:, :, :, sel].mean(1)
            blocks += [_center(p.reshape(len(p), -1), image)]
        elif read == "latency":  # time and size of the peak of each type's mean voltage after motion onset
            course = volt[:, 20:80][:, :, sel].mean(3)  # (trials, samples, types)
            blocks += [_center(course.argmax(1).astype(float), image), _center(course.max(1), image)]
            break
        elif read == "phase":  # phase and amplitude of each type's mean voltage at the oscillation frequency
            course = volt[:, a:b][:, :, sel].mean(3)
            spectrum = np.fft.rfft(course - course.mean(1, keepdims=True), axis=1)
            frequency = np.fft.rfftfreq(course.shape[1], SAMPLE_MS / 1000)
            k = int(np.argmin(np.abs(frequency - 28.0)))
            z = spectrum[:, k]
            blocks += [_center(np.abs(z), image), _center(np.cos(np.angle(z)), image), _center(np.sin(np.angle(z)), image)]
        else:
            raise ValueError(read)
    return np.concatenate([b.reshape(len(b), -1) for b in blocks], 1), image


CANDIDATES = (
    "volt|t4t5|final120",  # the frozen article readout, recomputed from the new recording
    "volt|t4t5|motion", "volt|t4t5|early", "volt|t4t5|timecourse",
    "volt_mean|t4t5|timecourse",
    "volt|t4t5_upstream|final120", "volt|t4t5_upstream|motion", "volt|upstream|motion", "volt|all|motion",
    "volt_cellnorm|t4t5|final120", "volt_cellnorm|t4t5|motion", "volt_cellnorm|t4t5_upstream|motion",
    "popvector|t4t5|final120", "popvector|t4t5|motion", "popvector|t4t5|timecourse",
    "topds|t4t5|final120", "topds|t4t5|motion",
    "hidden|t4t5|final120", "hidden|t4t5|motion", "hidden|t4t5_upstream|motion",
    "hidden_meanstd|t4t5|motion",
    "spike|t4t5|final120", "spike|t4t5|motion", "spike|t4t5_upstream|motion",
    "latency|t4t5|motion", "latency|t4t5_upstream|motion",
    "phase|t4t5|motion", "phase|t4t5_upstream|motion",
    # second round, around the first round's leader (cell-normalized voltage)
    "volt_cellnorm|all|motion", "volt_cellnorm|t4t5_upstream|final120", "volt_cellnorm|t4t5_upstream|early",
    "volt_cellnorm|t4t5_upstream|timecourse", "volt_cellnorm|upstream|motion",
)


def _cv(x, direction, image, seed=20260930):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    scores = []
    for train, test in GroupKFold(6).split(x, direction, image):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000, random_state=seed))
        model.fit(x[train], direction[train].astype(int))
        scores.append(float(balanced_accuracy_score(direction[test].astype(int), model.predict(x[test]))))
    return scores


def select(*, output, edge=None):
    trials = _load(output, {"development"})
    edge_data = dict(np.load(Path(edge) / "edge-cells.npz")) if edge else None
    direction = trials["direction"]
    results = {}
    for name in CANDIDATES:
        if name.split("|")[0] in ("popvector", "topds") and edge_data is None:
            continue
        x, image = _features(trials, name, edge_data)
        folds = _cv(x, direction, image)
        results[name] = {"features": int(x.shape[1]), "fold_balanced_accuracy": folds,
                         "mean_balanced_accuracy": float(np.mean(folds))}
        print(f"{name:34s} {x.shape[1]:5d} {np.mean(folds):.4f}", flush=True)
    winner = max(results, key=lambda n: results[n]["mean_balanced_accuracy"])
    report = {"protocol": "six-fold grouped cross-validation by complete photograph on the 48 development photographs only",
              "photographs": int(len(np.unique(trials["image"]))), "candidates": results, "selected": winner}
    (Path(output) / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print("selected", winner)
    return report


def score(*, output, name, config, edge=None, device="cpu"):
    """The article's held-out evaluation of one readout (decoder, bootstrap, permutation, subspace)."""
    from scipy.stats import pearsonr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score

    from .natural_geometry import (
        _bootstrap_interval, _learn_subspace, _safe_corr, _standardize_train, circular_distance_degrees,
    )

    contract = json.loads(Path(config).read_text())
    cfg, seed = contract["analysis"], int(contract["seed"])
    trials = _load(output, {"development", "final"})
    edge_data = dict(np.load(Path(edge) / "edge-cells.npz")) if edge else None
    x_raw, image = _features(trials, name, edge_data)
    direction = trials["direction"].astype(np.float32)
    split = trials["split"]
    test_mask = split == "final"
    train_mask = ~test_mask
    x, keep, _, _ = _standardize_train(x_raw, train_mask)
    decoder = LogisticRegression(C=0.3, max_iter=3000, random_state=seed)
    decoder.fit(x[train_mask], direction[train_mask].astype(int))
    prediction = decoder.predict(x[test_mask]).astype(np.float32)
    truth = direction[test_mask]
    accuracy = float(balanced_accuracy_score(truth, prediction))
    error = circular_distance_degrees(truth, prediction)
    test_images = np.unique(image[test_mask])
    per_image_accuracy = [float(np.mean(prediction[image[test_mask] == i] == truth[image[test_mask] == i]))
                          for i in test_images]
    per_image_error = [float(np.mean(error[image[test_mask] == i])) for i in test_images]
    rng = np.random.default_rng(seed + 90)
    repeats = int(cfg["bootstrap_replicates"])
    null = []
    for _ in range(repeats):
        shuffled = truth.copy()
        for i in test_images:
            local = image[test_mask] == i
            shuffled[local] = rng.permutation(shuffled[local])
        null.append(float(np.mean(prediction == shuffled)))
    pair_i, pair_j = np.triu_indices(len(x), 1)
    target = np.deg2rad(circular_distance_degrees(direction[pair_i], direction[pair_j])).astype(np.float32)
    learned, distance, _, _, meta = _learn_subspace(x, target, pair_i, pair_j, train_mask, cfg, seed, device)
    categories = {"train-train": train_mask[pair_i] & train_mask[pair_j],
                  "test-test": test_mask[pair_i] & test_mask[pair_j],
                  "train-test": train_mask[pair_i] ^ train_mask[pair_j]}
    result = {
        "readout": name,
        "features": int(x.shape[1]),
        "held_out_direction_balanced_accuracy": accuracy,
        "held_out_direction_accuracy_95pct_image_bootstrap": _bootstrap_interval(per_image_accuracy, repeats, seed + 2),
        "held_out_circular_mean_absolute_error_degrees": float(error.mean()),
        "held_out_circular_mae_95pct_image_bootstrap": _bootstrap_interval(per_image_error, repeats, seed + 3),
        "held_out_label_permutation_p": float((1 + np.sum(np.asarray(null) >= accuracy)) / (repeats + 1)),
        "learned_subspace": meta,
        "learned_pair_correlations": {k: _safe_corr(pearsonr, distance[m], target[m]) for k, m in categories.items()},
    }
    (Path(output) / f"score-{name.replace('|', '_')}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))
    return result


def analyze_readout(*, config, readout_dir, name, edge=None, output=None, device="cpu"):
    """The article's scored analysis and learned-subspace figures for one readout.

    The scored numbers use the 60-photograph cohort as in ``natural_geometry.analyze``. Display
    photographs were recorded only as T4/T5 voltage, so the learned-subspace displays (2-D and
    3-D UMAPs, residual and retinotopic figures) show the 720 scored trials; the raw-voltage
    displays keep their full fit.
    """
    from scipy.stats import pearsonr, spearmanr
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score

    from .goodfire_tikz import (
        _render_deviations, _render_harmonics, _render_retinotopic, _render_statistics,
        _render_subspace_2d, _render_subspace_distance,
    )
    from .natural_geometry import (
        _bootstrap_interval, _learn_subspace, _safe_corr, _standardize_train, _umap_pair,
        circular_distance_degrees,
    )

    contract = json.loads(Path(config).read_text())
    cfg, seed = contract["analysis"], int(contract["seed"])
    root = Path(contract["output_root"])
    output = Path(output or root / "readout")
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "manifest.json").read_text())
    recording = dict(np.load(root / "axosim-optic-flow-voltage.npz"))
    full = dict(np.load(root / "analysis.npz"))
    data = _load(readout_dir, {"development", "final"})
    edge_data = dict(np.load(Path(edge) / "edge-cells.npz")) if edge else None
    x_raw, image = _features(data, name, edge_data)
    direction = data["direction"].astype(np.float32)
    # Align with the scored trials of the main recording (image-major, direction-minor).
    analysis_images = np.asarray([r["base_image_index"] for r in manifest["rows"]
                                  if r["evaluation_split"] != "display-only"])
    trial_mask = np.isin(recording["image_index"], analysis_images)
    if not (np.array_equal(recording["image_index"][trial_mask], image)
            and np.array_equal(recording["direction_degrees"][trial_mask], direction)):
        raise RuntimeError("readout trials do not match the scored recording")
    test_mask = data["split"] == "final"
    train_mask = ~test_mask
    x, keep, _, _ = _standardize_train(x_raw, train_mask)
    pair_i, pair_j = np.triu_indices(len(x), 1)
    target = np.deg2rad(circular_distance_degrees(direction[pair_i], direction[pair_j])).astype(np.float32)
    learned, learned_distance, projection, reconstruction, meta = _learn_subspace(
        x, target, pair_i, pair_j, train_mask, cfg, seed, device)
    categories = {"train-train": train_mask[pair_i] & train_mask[pair_j],
                  "test-test": test_mask[pair_i] & test_mask[pair_j],
                  "train-test": train_mask[pair_i] ^ train_mask[pair_j]}
    decoder = LogisticRegression(C=0.3, max_iter=3000, random_state=seed)
    decoder.fit(x[train_mask], direction[train_mask].astype(int))
    prediction = decoder.predict(x[test_mask]).astype(np.float32)
    truth = direction[test_mask]
    accuracy = float(balanced_accuracy_score(truth, prediction))
    error = circular_distance_degrees(truth, prediction)
    test_images = np.unique(image[test_mask])
    per_accuracy = [float(np.mean(prediction[image[test_mask] == i] == truth[image[test_mask] == i])) for i in test_images]
    per_error = [float(np.mean(error[image[test_mask] == i])) for i in test_images]
    rng = np.random.default_rng(seed + 90)
    repeats = int(cfg["bootstrap_replicates"])
    null = []
    for _ in range(repeats):
        shuffled = truth.copy()
        for i in test_images:
            local = image[test_mask] == i
            shuffled[local] = rng.permutation(shuffled[local])
        null.append(float(np.mean(prediction == shuffled)))
    residual = x - reconstruction
    residual_model = PCA(n_components=1, random_state=seed).fit(residual)
    residual_component = residual_model.transform(residual)[:, 0].astype(np.float32)
    angles = np.asarray(contract["stimulus"]["directions_degrees"])
    cube = x.reshape(len(np.unique(image)), len(angles), -1)
    spectrum = np.abs(np.fft.rfft(cube, axis=1)) ** 2
    harmonic = spectrum[:, 1:].mean(axis=(0, 2))
    harmonic = harmonic / max(float(harmonic.sum()), 1e-12)
    display = cfg["learned_subspace_umap"]
    learned_two, learned_three, _ = _umap_pair(learned, {**cfg, "umap_neighbors": display["n_neighbors"],
                                                          "umap_min_dist": display["min_dist"],
                                                          "umap_init": display.get("init", "spectral")}, seed + 3)
    neighbors = __import__("sklearn.neighbors", fromlist=["NearestNeighbors"]).NearestNeighbors(n_neighbors=11)
    neighbor_index = neighbors.fit(learned_two).kneighbors(return_distance=False)[:, 1:]
    metrics = {
        "status": "complete",
        "readout": name,
        "readout_selection": json.loads((Path(readout_dir) / "selection.json").read_text())["selected"],
        "features": int(x.shape[1]),
        "samples": int(len(x)),
        "chance_balanced_accuracy": 1 / len(angles),
        "held_out_direction_balanced_accuracy": accuracy,
        "held_out_direction_accuracy_95pct_image_bootstrap": _bootstrap_interval(per_accuracy, repeats, seed + 2),
        "held_out_circular_mean_absolute_error_degrees": float(error.mean()),
        "held_out_circular_mae_95pct_image_bootstrap": _bootstrap_interval(per_error, repeats, seed + 3),
        "held_out_label_permutation_p": float((1 + np.sum(np.asarray(null) >= accuracy)) / (repeats + 1)),
        "learned_subspace": meta,
        "learned_pair_correlations": {k: _safe_corr(pearsonr, learned_distance[m], target[m]) for k, m in categories.items()},
        "harmonic_power_fraction_k1_to_k6": harmonic.tolist(),
        "learned_umap_same_direction_10nn_rate": float(np.mean(direction[neighbor_index] == direction[:, None])),
        "residual_component_explained": float(residual_model.explained_variance_ratio_[0]),
        "learned_component0_vs_image_statistics_spearman": {
            n: float(spearmanr(PCA(n_components=1, random_state=seed).fit_transform(learned)[:, 0],
                               recording["image_statistics"][trial_mask][:, k]).statistic)
            for k, n in enumerate(["mean luminance", "RMS contrast", "edge energy"])},
        "display_note": "learned-subspace displays show the 720 scored trials; raw-voltage displays the full recording",
    }
    metrics["claim_gate"] = {
        "accuracy_above_twice_chance": accuracy > 2 / len(angles),
        "permutation_p_below_0_05": metrics["held_out_label_permutation_p"] < 0.05,
        "held_out_learned_distance_correlation_positive": metrics["learned_pair_correlations"]["test-test"] > 0,
    }
    metrics["claim_gate"]["passed"] = all(metrics["claim_gate"].values())
    (output / "analysis-summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
    scored_recording = {k: (v[trial_mask] if k in ("voltage_mv", "image_index", "direction_degrees", "image_statistics") else v)
                        for k, v in recording.items()}
    analysis = {
        "learned": learned, "learned_distance": learned_distance, "pair_i": pair_i, "pair_j": pair_j,
        "target_angular_distance": target, "train_mask": train_mask, "test_mask": test_mask,
        "display_learned_umap_2d": learned_two, "display_learned_umap_3d": learned_three,
        "activation_umap_2d": full["activation_umap_2d"][trial_mask],
        "activation_umap_3d": full["activation_umap_3d"][trial_mask],
        "activation_residual_component": residual_component,
        "residual_explained": residual_model.explained_variance_ratio_[0],
        "image_statistics": recording["image_statistics"][trial_mask], "harmonic_power": harmonic,
        "projection": projection, "prediction": prediction, "truth": truth,
    }
    np.savez_compressed(output / "analysis.npz", **analysis)
    np.savez_compressed(output / "axosim-optic-flow-voltage.npz", **scored_recording)
    (output / "manifest.json").write_text(json.dumps(manifest))
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    paths = [_render_subspace_distance(analysis, metrics, figures), _render_subspace_2d(scored_recording, analysis, figures),
             _render_deviations(analysis, figures), _render_statistics(analysis, figures),
             _render_harmonics(analysis, figures), _render_retinotopic(manifest, scored_recording, analysis, figures)]
    print(json.dumps({k: metrics[k] for k in ("held_out_direction_balanced_accuracy", "learned_pair_correlations",
                                              "learned_subspace", "claim_gate")}, indent=1, default=str))
    print([str(p) for p in paths])
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("record", "edge-cells", "select", "score", "held", "analyze", "held-summary"):
        p = sub.add_parser(command)
        p.add_argument("--config", type=Path, default=Path("configs/natural_geometry_small.json"))
        p.add_argument("--output", type=Path, default=Path("data/motion_readouts_small"))
        p.add_argument("--device", default="cuda")
        p.add_argument("--edge", type=Path, default=None)
        p.add_argument("--name", default=None)
    args = parser.parse_args()
    if args.command == "record":
        record(config=args.config, output=args.output, device=args.device)
    elif args.command == "edge-cells":
        edge_cells(config=args.config, output=args.output, device=args.device)
    elif args.command == "held-summary":
        held_summary(output=args.output)
    elif args.command == "analyze":
        analyze_readout(config=args.config, readout_dir=args.output, name=args.name, edge=args.edge, device=args.device)
    elif args.command == "held":
        held(config=args.config, output=args.output, device=args.device)
    elif args.command == "select":
        select(output=args.output, edge=args.edge)
    else:
        score(output=args.output, name=args.name, config=args.config, edge=args.edge, device=args.device)


if __name__ == "__main__":
    main()
