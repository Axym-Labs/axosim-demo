"""Database, preset and export passes of the connectome demo for the small AxoSim model.

The protocol of ``demo_database`` (gray warmup, five-second image hold, latent space, orbit statistics,
free-state perturbations) and its statistics (``demo_reference``) are unchanged; the circuit is
``browser_small.SmallSimulator``, stepped every ms, recorded every 4 ms. Differences from the first
generation: the perturbed free state of a cell is its 32 GRU values, 64 filter traces and activity, and
video frames are interpolated to 1 ms. Because one image costs 23 s of simulated circuit time, every
database image runs the hold (descriptor, retrieval, orbit statistics) and a random, category-stratified
subset also runs the perturbation test, whose return times give the reference percentiles.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import demo_database as base
from . import demo_reference as ref
from .browser_small import BLOCK_MS, BLOCK_SAMPLES, COLUMNS, DEFAULT_CONFIG, SmallSimulator, load_small_runtime, retinal_lattice

STAT_KEYS = base.STAT_KEYS
PERTURBATION_KEYS = ("return_ratio", "returned_seeds", "return_time", "return_time_seeds", "initial_distance")


class SmallRunner:
    """Warm circuit, image hold and perturbation test with the small model."""

    def __init__(self, *, config=DEFAULT_CONFIG, device="cuda"):
        reference, network, contract = load_small_runtime(config=config, device=device)
        self.contract = contract
        self.protocol = contract["image_protocol"]
        self.sim = SmallSimulator(reference, network, contract, device=device)
        self.lattice = retinal_lattice(network)
        self.device = torch.device(device)
        del reference
        self.warm_state, self.warm_record = self._warmup()

    @torch.no_grad()
    def _warmup(self):
        state = self.sim.zeros(1)
        gray = torch.full((1, COLUMNS), self.contract["stimulus"]["gray_level"], device=self.device)
        records = [self.sim.step_block(gray, state)[0] for _ in range(ref.blocks_for(self.protocol["warmup_seconds"]))]
        return state, torch.cat(records)

    def loader(self, paths, batch):
        return torch.utils.data.DataLoader(
            base._Images(paths, self.lattice, self.contract["stimulus"]),
            batch_size=batch, num_workers=4, shuffle=False, collate_fn=np.stack,
        )

    @torch.no_grad()
    def hold(self, samples, *, sigma=False, keep_recorded=True):
        """Constant-image hold for (B, 721) samples from the warm state."""
        batch = samples.shape[0]
        stimulus = torch.as_tensor(samples, device=self.device)
        state = self.sim.repeat(self.warm_state, batch)
        blocks = ref.blocks_for(self.protocol["hold_seconds"])
        lo, hi = (ref.sample_index(s) for s in self.protocol["perturbation"]["sigma_window_seconds"])
        recorded = torch.empty(batch, blocks * BLOCK_SAMPLES, len(self.sim.record), device=self.device)
        total = square = shift = None
        count = 0
        for block in range(blocks):
            self.sim.step_block(stimulus, state, out=recorded[:, block * BLOCK_SAMPLES:(block + 1) * BLOCK_SAMPLES])
            if sigma and lo <= block * BLOCK_SAMPLES and block * BLOCK_SAMPLES + BLOCK_SAMPLES - 1 < hi:
                value = self.sim.free_state(state)
                if shift is None:  # shifted sums keep the float32 variance accurate
                    shift, total, square = value, torch.zeros_like(value), torch.zeros_like(value)
                delta = value - shift
                total += delta
                square += delta * delta
                count += 1
        result = {"recorded": recorded, "state": state, "stimulus": stimulus}
        if sigma:
            mean = total / count
            result["sigma"] = torch.sqrt((square / count - mean * mean).clamp_min(0))
        return result


@torch.no_grad()
def perturbation_stability(sim, stimulus, state, sigma, recorded, protocol, *, generator):
    """``demo_reference.perturbation_stability`` for the small model's free state (97 values per cell).

    Branch 0 is the unperturbed continuation; branches 1..8 add ``amplitude * sigma * N(0, 1)`` to every
    free state value. Distances are measured on the recorded cells at the end of every 16 ms block.
    """
    cfg = protocol["perturbation"]
    batch = state["batch"]
    seeds = len(cfg["seeds"])
    branches = seeds + 1
    lo, hi = (ref.sample_index(s) for s in cfg["distance_orbit_seconds"])
    orbit = recorded[:, lo:hi]
    scale = orbit.std(dim=1, unbiased=False)
    mask = scale > cfg["sigma_floor"]
    scale = torch.where(mask, scale, torch.ones_like(scale))
    weight = mask.float()
    st = sim.repeat(state, branches)
    free = sim.free
    for seed in range(seeds):
        noise = torch.randn(sigma.shape, device=sigma.device, generator=generator) * (cfg["amplitude_sigma"] * sigma)
        copy = seed + 1
        st["h"].view(-1, free, branches, batch)[:, :, copy].add_(noise[..., :32].permute(2, 0, 1))
        st["tr"].view(-1, free, branches, batch)[:, :, copy].add_(noise[..., 32:96].permute(2, 0, 1))
        st["act"][sim.inputs:].view(free, branches, batch)[:, copy].add_(noise[..., 96])
        del noise
    branch_stimulus = stimulus.repeat(branches, 1)
    steps = ref.blocks_for(cfg["continuation_seconds"])
    count = weight.sum(dim=-1).clamp_min(1)
    orbit_scaled = orbit / scale[:, None, :] * weight[:, None, :]
    distances = []
    block = torch.empty(branches * batch, BLOCK_SAMPLES, len(sim.record), device=sim.device)
    for _ in range(steps):
        sim.step_block(branch_stimulus, st, out=block)
        current = block[:, -1].reshape(branches, batch, -1).permute(1, 0, 2)
        scaled = current / scale[:, None, :] * weight[:, None, :]
        rms = ref._cdist(scaled, orbit_scaled) / torch.sqrt(count)[:, None, None]
        distances.append(rms.min(dim=-1).values)
    distance = torch.stack(distances, dim=-1)
    control, perturbed = distance[:, :1], distance[:, 1:]
    excess = (perturbed - control) / perturbed[..., :1].clamp_min(1e-12)
    late = round(cfg["late_seconds"] / ref.BLOCK_SECONDS)
    per_seed = excess[..., -late:].median(dim=-1).values
    return_time = excess.clamp_min(0).sum(dim=-1) * ref.BLOCK_SECONDS
    return {
        "return_ratio": per_seed.median(dim=1).values,
        "returned_seeds": (per_seed < cfg["return_threshold"]).sum(dim=1),
        "return_time": return_time.median(dim=1).values,
        "return_time_seeds": return_time,
        "initial_distance": perturbed[..., 0].mean(dim=1),
    }


def _stratified(rows, count, seed):
    """Indices of a category-stratified random subset of ``rows``."""
    rng = np.random.default_rng(seed)
    by_category = {}
    for index, row in enumerate(rows):
        by_category.setdefault(row["category"], []).append(index)
    per = int(np.ceil(count / len(by_category)))
    chosen = []
    for members in by_category.values():
        chosen.extend(rng.choice(members, size=min(per, len(members)), replace=False).tolist())
    return sorted(rng.choice(chosen, size=min(count, len(chosen)), replace=False).tolist())


def tau_reference_sample(rows, size, seed):
    """Ids of a proportional category-stratified random sample: each category contributes in proportion
    to its share of ``rows`` (largest remainders), drawn uniformly within the category."""
    rng = np.random.default_rng(seed)
    by_category = {}
    for row in rows:
        by_category.setdefault(row["category"], []).append(row["id"])
    names = sorted(by_category)
    exact = np.array([size * len(by_category[name]) / len(rows) for name in names])
    counts = np.floor(exact).astype(int)
    for index in np.argsort(-(exact - counts))[: size - counts.sum()]:
        counts[index] += 1
    chosen = []
    for name, count in zip(names, counts, strict=True):
        chosen.extend(rng.choice(sorted(by_category[name]), size=count, replace=False).tolist())
    return sorted(chosen), {name: int(count) for name, count in zip(names, counts, strict=True)}


def fit_latent(db, work, *, config=DEFAULT_CONFIG, batch=96, manifest=None):
    """Pass 1: standardization, principal components and density reference (as ``demo_database``)."""
    runner = SmallRunner(config=config)
    cfg = runner.contract["latent"]
    rows = base.read_manifest(db, manifest)
    rng = np.random.default_rng(cfg["random_seed"])
    chosen = _stratified(rows, cfg["fit_images"], cfg["random_seed"])
    paths = [base.image_path(db, rows[i]) for i in chosen]
    states = []
    hold_samples = ref.blocks_for(runner.protocol["hold_seconds"]) * BLOCK_SAMPLES
    started = time.monotonic()
    for number, samples in enumerate(runner.loader(paths, batch)):
        recorded = runner.hold(samples)["recorded"]
        pick = torch.as_tensor(
            np.stack([rng.choice(hold_samples, cfg["fit_samples_per_image"], replace=False) for _ in range(len(samples))]),
            device=recorded.device)
        states.append(recorded.gather(1, pick[..., None].expand(-1, -1, recorded.shape[-1])).cpu())
        del recorded
        print(f"fit pass {(number + 1) * batch}/{len(paths)} {time.monotonic() - started:.0f}s", flush=True)
    states = torch.cat(states).reshape(-1, states[0].shape[-1]).double()
    mean = states.mean(0)
    scale = states.std(0, unbiased=False)
    scale = torch.where(scale > 1e-6, scale, torch.ones_like(scale))
    standardized = ((states - mean) / scale).to(runner.device)
    _, singular, vh = torch.linalg.svd(standardized - standardized.mean(0), full_matrices=False)
    components = vh[: cfg["pca_components"]]
    signs = torch.sign(components[torch.arange(len(components)), components.abs().argmax(1)])
    components = components * signs[:, None]
    explained = float((singular[: cfg["pca_components"]] ** 2).sum() / (singular**2).sum())
    latent = ref.Latent(mean.float().numpy(), scale.float().numpy(), components.float().cpu().numpy())
    projected = latent.project(states.float().to(runner.device))
    reference_index = rng.choice(len(projected), size=min(cfg["density_reference_states"], len(projected)), replace=False)
    reference, quant = base.quantize(projected[reference_index].cpu().numpy())
    reference_t = torch.as_tensor(reference, device=runner.device)
    radius = ref.knn_radius(reference_t, reference_t, cfg["density_neighbors"] + 1)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    np.savez(
        work / "latent.npz",
        mean=latent.mean, scale=latent.scale, components=latent.components,
        density_reference_q=(reference / quant).round().astype(np.int8), density_quant=quant,
        density_sorted_radius=np.sort(radius.cpu().numpy()).astype(np.float32),
        fit_states_latent=projected.cpu().numpy().astype(np.float32),
        fit_image_index=np.repeat(np.asarray(chosen), cfg["fit_samples_per_image"]),
        warm_record=runner.warm_record.cpu().numpy(),
    )
    summary = {"images": len(chosen), "states": len(states), "explained_variance": explained,
               "seconds": time.monotonic() - started}
    (work / "latent-summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def run_database(db, work, *, config=DEFAULT_CONFIG, manifest=None, perturbed_images=1000, hold_batch=96,
                 perturbation_batch=14, chunk=768, seed=7, budget_seconds=None, first_ids=None, tau_reference=None):
    """Pass 2: hold statistics for every image of the manifest; the perturbation test for a stratified
    subset of ``perturbed_images``, or for the ids of ``tau_reference`` (a ``tau-reference`` JSON). Images
    listed in ``first_ids`` (e.g. the bundled fallback set) run first, the rest in id order. Resumable:
    images already in a chunk are skipped, except tau-reference images that ran only the hold, which run
    again with the perturbation test (the simulated hold is bitwise the same; its statistics differ only
    by float rounding of the batched reductions, at most 2e-5 relative).
    With ``budget_seconds`` the pass stops after the chunk that exceeds it, leaving a random subset."""
    runner = SmallRunner(config=config)
    latent, density = base.load_latent(work, runner.device)
    density["k"] = runner.contract["latent"]["density_neighbors"]
    rows = base.read_manifest(db, manifest)
    if tau_reference is not None:
        perturbed = set(json.loads(Path(tau_reference).read_text())["ids"])
    else:
        perturbed = set(rows[i]["id"] for i in _stratified(rows, perturbed_images, seed))
    if first_ids is not None:
        first = set(first_ids)
        rows = [row for row in rows if row["id"] in first] + [row for row in rows if row["id"] not in first]
    out = Path(work) / "chunks"
    out.mkdir(parents=True, exist_ok=True)
    done_ids, done_perturbed = set(), set()
    for path in out.glob("*.npz"):
        part = np.load(path)
        done_ids.update(part["ids"].tolist())
        done_perturbed.update(part["ids"][part["perturbed"].astype(bool)].tolist())
    rows = [row for row in rows if row["id"] not in done_ids or (row["id"] in perturbed and row["id"] not in done_perturbed)]
    seeds = len(runner.protocol["perturbation"]["seeds"])
    started = time.monotonic()
    total = 0
    for first in range(0, len(rows), chunk):
        part = rows[first:first + chunk]
        generator = torch.Generator(device=runner.device).manual_seed(seed + first)
        results = {}
        groups = (
            ([row for row in part if row["id"] not in perturbed], hold_batch, False),
            ([row for row in part if row["id"] in perturbed], perturbation_batch, True),
        )
        for group, batch, with_perturbation in groups:
            for offset, samples in zip(range(0, len(group), batch),
                                       runner.loader([base.image_path(db, row) for row in group], batch), strict=True):
                ids = [row["id"] for row in group[offset:offset + batch]]
                hold = runner.hold(samples, sigma=with_perturbation)
                stats = ref.image_statistics(hold["recorded"], runner.warm_record, latent, density, runner.protocol)
                if with_perturbation:
                    stats.update(perturbation_stability(runner.sim, hold["stimulus"], hold["state"], hold.pop("sigma"),
                                                        hold["recorded"], runner.protocol, generator=generator))
                else:
                    nan = torch.full((len(ids),), float("nan"))
                    stats.update(return_ratio=nan, returned_seeds=torch.full((len(ids),), -1), return_time=nan,
                                 return_time_seeds=torch.full((len(ids), seeds), float("nan")), initial_distance=nan)
                for index, image_id in enumerate(ids):
                    results[image_id] = {key: stats[key][index].detach().cpu().numpy() for key in (*STAT_KEYS, "descriptor")}
                    results[image_id]["perturbed"] = np.bool_(with_perturbation)
                del hold, stats
        ids = [row["id"] for row in part]
        path = out / f"{ids[0]}-{len(ids)}.npz"
        while path.exists():  # never overwrite an earlier chunk
            path = path.with_name(path.stem + "-b.npz")
        np.savez(path, ids=np.asarray(ids),
                 **{key: np.stack([results[i][key] for i in ids]) for key in (*STAT_KEYS, "descriptor", "perturbed")})
        total += len(ids)
        elapsed = time.monotonic() - started
        print(f"database {total}/{len(rows)} {total / elapsed:.2f} img/s {elapsed:.0f}s", flush=True)
        if budget_seconds is not None and elapsed > budget_seconds:
            print("budget reached; stopping after this chunk", flush=True)
            break
    return merge_chunks(work)


def merge_chunks(work):
    """``demo_database.merge_chunks`` where a perturbed row of an image replaces its hold-only row."""
    parts = [np.load(path) for path in sorted((Path(work) / "chunks").glob("*.npz"))]
    merged = {key: np.concatenate([part[key] for part in parts]) for key in parts[0].files}
    order = np.lexsort((~merged["perturbed"].astype(bool), merged["ids"]))
    ids = merged["ids"][order]
    keep = order[np.r_[True, ids[1:] != ids[:-1]]]
    merged = {key: value[keep] for key, value in merged.items()}
    np.savez(Path(work) / "database-stats.npz", **merged)
    return {"images": len(merged["ids"]), "stable_fraction": float(merged["stable_orbit"].mean())}


def video_ms(frames, fps, seconds):
    """Linear-in-time interpolation of per-frame lattice samples at every ms."""
    frames = np.asarray(frames, dtype=np.float64)
    count = math.ceil(seconds / 0.001 - 1e-9)
    position = np.arange(count, dtype=np.float64) * 0.001 * fps
    lower = np.minimum(np.floor(position).astype(int), len(frames) - 1)
    upper = np.minimum(lower + 1, len(frames) - 1)
    alpha = (position - np.floor(position))[:, None]
    return frames[lower] * (1 - alpha) + frames[upper] * alpha


@torch.no_grad()
def run_videos(clips, work, *, config=DEFAULT_CONFIG):
    """Simulate each preset clip from the gray-warm state; keep the latent state at every block end."""
    runner = SmallRunner(config=config)
    latent, _ = base.load_latent(work, runner.device)
    cfg = runner.contract["stimulus"]
    norm = cfg["normalization"]
    out = Path(work) / "videos"
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for clip in json.loads(Path(clips).read_text()):
        raw, fps = base.video_lattice(clip["path"], runner.lattice, cfg)
        samples = video_ms(raw.astype(np.float64) / 65535, fps, len(raw) / fps)
        samples = ref.normalize_samples(samples, mean=norm["mean"], std=norm["standard_deviation"], clip=tuple(norm["clip"]))
        blocks = len(samples) // BLOCK_MS
        stimulus = torch.as_tensor(samples[: blocks * BLOCK_MS].reshape(blocks, 1, BLOCK_MS, COLUMNS), device=runner.device)
        state = runner.sim.clone(runner.warm_state)
        states = [runner.sim.step_block(stimulus[block], state)[0, -1].clone() for block in range(blocks)]
        z = latent.project(torch.stack(states)).cpu().numpy()
        np.savez(out / f"{clip['id']}.npz", raw=raw, fps=fps, latent=z)
        summary.append({"id": clip["id"], "frames": len(raw), "fps": fps, "blocks": blocks})
        print(json.dumps(summary[-1]), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def reference_quantiles(work):
    """``demo_database.reference_quantiles`` with the return-time rows from the perturbed subset."""
    stats = np.load(Path(work) / "database-stats.npz")
    stable = stats["stable_orbit"].astype(bool)
    tested = stable & stats["perturbed"].astype(bool)
    sample = Path(work) / "tau-reference.json"
    if sample.exists():  # only the representative sample, not earlier perturbed images outside it
        tested &= np.isin(stats["ids"], json.loads(sample.read_text())["ids"])
    q = np.linspace(0, 1, 1001)
    quantiles = {key: np.quantile(stats[key].astype(np.float64), q).tolist()
                 for key in ("latent_speed", "path_density_percentile")}
    for key in ("orbit_radius", "orbit_speed", "orbit_density_percentile", "orbit_frequency_hz"):
        quantiles[key] = np.quantile(stats[key][stable].astype(np.float64), q).tolist()
    quantiles["return_time"] = np.quantile(stats["return_time"][tested].astype(np.float64), q).tolist()
    seeds = stats["return_time_seeds"][tested]
    half = seeds.shape[1] // 2
    a = np.log(np.median(seeds[:, :half], axis=1) + 1e-6)
    b = np.log(np.median(seeds[:, half:], axis=1) + 1e-6)
    r = float(np.corrcoef(a, b)[0, 1])
    return {
        "images": len(stable),
        "stableImages": int(stable.sum()),
        "stableFraction": float(stable.mean()),
        "perturbedImages": int(stats["perturbed"].sum()),
        "perturbedStableImages": int(tested.sum()),
        "frequencyModes": {
            f"{value:.2f}": int(count)
            for value, count in zip(*np.unique(np.round(stats["orbit_frequency_hz"][stable], 2), return_counts=True), strict=True)
        },
        "reliability": {"return_time_split_half": r, "return_time_spearman_brown": 2 * r / (1 + r)},
        "quantiles": {k: [round(v, 6) for v in vals] for k, vals in quantiles.items()},
    }


@torch.no_grad()
def write_test_vectors(output, *, db="data/demo-image-db", config=DEFAULT_CONFIG, gray_blocks=12, image_blocks=13):
    """Fixed inputs and PyTorch outputs for the browser parity check. From rest, the photoreceptors see
    uniform gray for ``gray_blocks`` blocks, then the first database image for ``image_blocks`` blocks
    (16 ms each); the recorded cells every 4 ms from the CUDA kernel and from the unfolded port, and the
    kernel's free state at the end."""
    reference, network, contract = load_small_runtime(config=config, device="cuda")
    sim = SmallSimulator(reference, network, contract, device="cuda")
    row = base.read_manifest(db)[0]
    samples = base.image_samples(base.image_path(db, row), retinal_lattice(network), contract["stimulus"])
    gray = np.full(COLUMNS, contract["stimulus"]["gray_level"], dtype=np.float32)
    program = [gray] * (gray_blocks * BLOCK_MS) + [samples] * (image_blocks * BLOCK_MS)
    state = sim.zeros(1)
    unfolded_state = reference.initial_recurrent_state(1)
    recorded, unfolded = [], []
    for t, frame in enumerate(program):
        frame = torch.as_tensor(np.asarray(frame, dtype=np.float32)[None], device="cuda")
        sim.clamp(frame, state)
        sim.step_ms(state)
        unfolded_state = reference.advance_ms(frame, unfolded_state)
        if t % 4 == 3:
            recorded.append(state["act"].index_select(0, sim.record)[:, 0].cpu().numpy())
            unfolded.append(unfolded_state["activity"].index_select(0, sim.record)[:, 0].cpu().numpy())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    recorded, unfolded = np.asarray(recorded, dtype="<f4"), np.asarray(unfolded, dtype="<f4")
    (output / "recorded.bin").write_bytes(recorded.tobytes())
    (output / "recorded-unfolded.bin").write_bytes(unfolded.tobytes())
    free = sim.free_state(state)[:, 0].cpu().numpy().astype("<f4")
    (output / "free-state.bin").write_bytes(free.tobytes())
    meta = {"image_id": row["id"], "samples": samples.astype(float).round(8).tolist(), "gray_blocks": gray_blocks,
            "image_blocks": image_blocks, "recorded_samples": len(recorded), "records": int(len(sim.record)),
            "free_cells": int(sim.free), "state_size": int(free.shape[1]),
            "max_abs_kernel_vs_unfolded": float(np.abs(recorded - unfolded).max()),
            "activity_scale": float(np.abs(unfolded).max())}
    (output / "vectors.json").write_text(json.dumps(meta))
    return {key: value for key, value in meta.items() if key != "samples"}


def finalize(work, db, site, hub, *, config=DEFAULT_CONFIG, fallback_ids=None):
    """Merge the database chunks, fit the UMAPs and the state cloud, and export the site assets
    (``site``: latent, state cloud, reference statistics, preset trajectories, bundled fallback database)
    and the Hub dataset index (``hub/db``)."""
    work, db, site, hub = Path(work), Path(db), Path(site), Path(hub)
    merged = merge_chunks(work)
    umaps = base.fit_umaps(work, config=config)
    latent_images = json.loads((work / "latent-summary.json").read_text())["images"]

    def reference(path):
        return reference_quantiles(path) | {"latentImages": latent_images}

    base.export_site(work, site, clips=work / "clips.json", reference=reference)
    ids = json.loads(Path(fallback_ids).read_text()) if fallback_ids else None
    fallback = base.export_database(db, work, site / "fallback-db" / "db", ids=ids, sharded=False) if ids else None
    primary = base.export_database(db, work, hub / "db")
    return {"merged": merged, "umaps": umaps, "fallback": fallback, "primary": primary}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit-latent")
    run = sub.add_parser("run-db")
    for command in (fit, run):
        command.add_argument("--db", type=Path, required=True)
        command.add_argument("--work", type=Path, required=True)
        command.add_argument("--manifest", type=Path)
    run.add_argument("--perturbed-images", type=int, default=1000)
    run.add_argument("--hold-batch", type=int, default=96)
    run.add_argument("--perturbation-batch", type=int, default=14)
    run.add_argument("--chunk", type=int, default=768)
    run.add_argument("--budget-seconds", type=float)
    run.add_argument("--first-ids", type=Path, help="JSON list of ids to run first")
    run.add_argument("--tau-reference", type=Path, help="tau-reference JSON: run the perturbation test for these ids")
    sample = sub.add_parser("tau-reference", help="proportional category-stratified sample for the tau percentiles")
    sample.add_argument("--db", type=Path, required=True)
    sample.add_argument("--manifest", type=Path)
    sample.add_argument("--size", type=int, required=True)
    sample.add_argument("--seed", type=int, default=11)
    sample.add_argument("--output", type=Path, required=True)
    videos = sub.add_parser("run-videos", help="simulate the preset clips listed in <work>/clips.json")
    videos.add_argument("--work", type=Path, required=True)
    final = sub.add_parser("finalize", help="UMAPs, state cloud and site / Hub exports")
    final.add_argument("--work", type=Path, required=True)
    final.add_argument("--db", type=Path, required=True)
    final.add_argument("--site", type=Path, required=True)
    final.add_argument("--hub", type=Path, required=True)
    final.add_argument("--fallback-ids", type=Path)
    vectors = sub.add_parser("test-vectors", help="fixed-input fixtures for the browser parity test")
    vectors.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fit-latent":
        result = fit_latent(args.db, args.work, manifest=args.manifest)
    elif args.command == "run-db":
        result = run_database(args.db, args.work, manifest=args.manifest, perturbed_images=args.perturbed_images,
                              hold_batch=args.hold_batch, perturbation_batch=args.perturbation_batch, chunk=args.chunk,
                              budget_seconds=args.budget_seconds,
                              first_ids=json.loads(args.first_ids.read_text()) if args.first_ids else None,
                              tau_reference=args.tau_reference)
    elif args.command == "tau-reference":
        rows = base.read_manifest(args.db, args.manifest)
        ids, counts = tau_reference_sample(rows, args.size, args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"size": args.size, "seed": args.seed, "images": len(rows),
                                           "per_category": counts, "ids": ids}))
        result = {"size": len(ids), "images": len(rows), "per_category": counts}
    elif args.command == "run-videos":
        result = run_videos(args.work / "clips.json", args.work)
    elif args.command == "finalize":
        result = finalize(args.work, args.db, args.site, args.hub, fallback_ids=args.fallback_ids)
    else:
        result = write_test_vectors(args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
