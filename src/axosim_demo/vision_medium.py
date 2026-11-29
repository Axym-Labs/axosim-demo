"""Second-generation AxoSim (the medium or the small model) on the exact expanded FlyVis visual graph.

The first-generation adapter (``vision_axosim.AxoSimFlyVis``) fed graded
currents into AxoSim-Lite's four-sample patch step, so every edge was delayed
by one block. The medium model steps once per millisecond from binary events
on 1,278 channels (639 dendritic sites, excitatory and inhibitory). Here the
graph is propagated every millisecond:

* every cell transmits its normalized soma voltage ``(V - VOLTAGE_OFFSET) /
  VOLTAGE_SCALE`` (the quantity the first adapter transmitted), retinal input
  cells transmit the clamped luminance;
* the signed input of a target, ``gain * sum_e w_e * activity_source(e)``, is
  read as an expected number of events per millisecond: its positive part on
  the excitatory channels, its negative part on the inhibitory channels,
  spread uniformly over the 639 sites (the mean field of Poisson events, as the
  first adapter averaged its route features over all routes);
* the expected sum of site rows enters the model through its summed-input
  path, which reproduces the event path exactly for integer events
  (``verify_summed_path``).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from axosim.neuron.data import EXCITATORY
from axosim.neuron.models import VOLTAGE_OFFSET, VOLTAGE_SCALE, load_model

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "data/checkpoints/axosim-medium.pt"
MEDIUM_SHA256 = "0c359c29ef03387c034e5ec8aaea4b1585df854aa6a9524ed724d070759e87ad"
# The frozen second-generation checkpoints this adapter accepts: the medium model (GRU width 128) and
# the small population model (GRU width 32, rank-16 site rows), runs/second-iteration/full/{medium,small}.
KNOWN_CHECKPOINTS = {
    MEDIUM_SHA256: "medium",
    "563cbad03787b198040031c56ff1b9c05b4d176fd0013d372969615cfc67c36a": "small",
}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_medium(checkpoint=DEFAULT_CHECKPOINT, device="cpu"):
    """A frozen second-generation checkpoint (medium or small) and the names of its trained cells."""
    if _sha256(checkpoint) not in KNOWN_CHECKPOINTS:
        raise ValueError("AxoSim checkpoint differs from the frozen protocol")
    model, saved = load_model(checkpoint, device=device)
    return model.eval(), saved


class SummedCore:
    """One cell type of a trained ``Neuron``, advanced one ms at a time from summed site rows.

    This is ``axosim.neuron.step.Stepper.step`` after its event summation, with the
    cell embedding of a single cell broadcast over all rows. State: filter traces
    and the GRU state of every row.
    """

    def __init__(self, model, cell_index, device, exact=False):
        c = model.config
        self.exact = bool(exact)
        assert all(block.mlp is None for block in model.blocks) and c.core == "gru" or self.exact
        assert c.core in ("gru", "lstm") and c.patch == 1 and c.substeps == 1 and not (
            c.compartment or c.soma_width or c.branches or c.spike_feedback or c.input_delays
        ), "unsupported configuration"
        self.device = torch.device(device)
        self.cell_index = int(cell_index)
        # Constants of the cell are evaluated once on the CPU, where tied_sites sums deterministically.
        model = model.cpu().eval()
        with torch.no_grad():
            sites = model.site_table()
            self.table = (sites[self.cell_index] if sites.dim() == 3 else sites).float().to(self.device)
            embedding = model.cell(torch.tensor([self.cell_index], device="cpu"))
            if embedding is None:
                self.shift = self.gain = None
            else:
                shift, log_gain = embedding.chunk(2, -1)
                self.shift, self.gain = shift.to(self.device), log_gain.exp().to(self.device)
            self.keep = (
                torch.exp(-1 / model.filters.log_tau.exp().clamp(min=0.5).flatten()).to(self.device)
                if c.synaptic_filters else None
            )
        self.model = model.to(self.device)
        # Mean site row of an excitatory and of an inhibitory event on this cell.
        self.excitatory_row = self.table[:EXCITATORY].mean(0)
        self.inhibitory_row = self.table[EXCITATORY:].mean(0)
        self.rows = self.table.shape[-1]
        self.filter_size = c.synaptic_filters * (c.filter_width or c.width)

    def initial_state(self, rows):
        traces = torch.zeros(rows, self.filter_size, device=self.device)
        hidden = [None] * len(self.model.blocks)
        return traces, hidden

    def summed_from_rates(self, excitatory, inhibitory):
        """Expected summed site rows for expected event counts per ms, ``(rows,)`` each."""
        return excitatory[:, None] * self.excitatory_row - inhibitory[:, None] * self.inhibitory_row

    @torch.no_grad()
    def step(self, summed, traces, hidden, return_spike=False):
        """Advance every row by one ms; returns the voltage (mV) and the new state."""
        model, c = self.model, self.model.config
        if c.site_rank:
            summed = model.site_map(summed)
        direct, filtered, _ = summed.split(model.split, -1)
        x = direct
        if c.synaptic_filters:
            traces = self.keep * traces + (1 - self.keep) * filtered
            x = x + (
                model.from_filters(traces) if c.filter_width
                else traces.view(len(x), c.synaptic_filters, -1).sum(1)
            )
        if self.gain is not None:
            x = x * self.gain + self.shift
        if c.input_mlp:
            x = x + model.input_mlp(x)
        drive = x
        hidden = list(hidden)
        if self.exact:  # the package's own block step (cuDNN), as in Stepper
            x = x[:, None]
            for index, block in enumerate(model.blocks):
                x, hidden[index] = block.step(x, hidden[index])
            x = x[:, 0]
        else:  # the same GRU equations through the fused GRU cell, about 8x faster at 45k rows
            for index, block in enumerate(model.blocks):
                rnn = block.mixer.rnn
                previous = hidden[index]
                previous = torch.zeros_like(x) if previous is None else previous[0]
                state = torch.gru_cell(block.norm(x), previous, rnn.weight_ih_l0, rnn.weight_hh_l0,
                                       rnn.bias_ih_l0, rnn.bias_hh_l0)
                x = x + state
                hidden[index] = state[None]
        if c.readout_input:
            x = torch.cat([x, drive], -1)
        spike, voltage = model.outputs(x)
        voltage = voltage[..., 0] * VOLTAGE_SCALE + VOLTAGE_OFFSET
        if return_spike:  # the spike logit of the ms as well
            return voltage, traces, hidden, spike
        return voltage, traces, hidden


@torch.no_grad()
def verify_summed_path(model, cell_index, *, rows=64, steps=200, rate=0.01, seed=0, device="cpu"):
    """Integer events through ``SummedCore`` against ``Stepper.step`` and ``Neuron.forward``."""
    from axosim.neuron.step import Stepper

    generator = torch.Generator(device="cpu").manual_seed(seed)
    channels = model.sites.shape[0]
    events = (torch.rand(rows, steps, channels, generator=generator, device="cpu") < rate).float()
    events[..., EXCITATORY:] *= -1
    events = events.to(device)
    cell = torch.full((rows,), int(cell_index), device=device)
    stepper = Stepper(model.to(device).eval(), cell)
    own = SummedCore(model, cell_index, device, exact=True)
    shared = SummedCore(model, cell_index, device, exact=True)
    fast = SummedCore(model, cell_index, device)
    # The same cell-embedding values as the stepper, which computes them for every row: this isolates
    # the summed-input path from the rounding of the embedding map at a different batch size.
    # The site table is likewise taken from the stepper: tied_sites sums with CUDA atomics, so two
    # evaluations of the table may differ in the last bit.
    shared.gain, shared.shift = stepper.gain[:1], stepper.shift[:1]
    shared.table = stepper.tables[int(cell_index)]
    shared.keep = stepper.keep
    fast.gain, fast.shift, fast.table, fast.keep = shared.gain, shared.shift, shared.table, shared.keep
    cores = (("own", own), ("shared", shared), ("fast", fast))
    states = {name: core.initial_state(rows) for name, core in cores}
    reference, paths = [], {name: [] for name, _ in cores}
    for t in range(steps):
        frame = events[:, t].contiguous()
        reference.append(stepper.step(frame)[1])
        for name, core in cores:
            voltage, traces, hidden = core.step(frame @ core.table, *states[name])
            states[name] = (traces, hidden)
            paths[name].append(voltage)
    reference = torch.stack(reference, 1)
    summed_path = torch.stack(paths["shared"], 1)
    own_path = torch.stack(paths["own"], 1)
    fast_path = torch.stack(paths["fast"], 1)
    import copy

    cpu_model = copy.deepcopy(model).cpu()  # the CUDA sequence path needs the optional fla kernels
    _, sequence = cpu_model(events.cpu(), cell.cpu())
    sequence = (sequence * VOLTAGE_SCALE + VOLTAGE_OFFSET).to(reference.device)
    return {
        "rows": rows,
        "steps": steps,
        "event_rate_per_channel_ms": rate,
        "events_per_ms_mean": float(events.abs().sum(-1).mean()),
        "stepper_vs_summed_max_abs_mv": float((reference - summed_path).abs().max()),
        "stepper_vs_summed_bitwise_equal": bool(torch.equal(reference, summed_path)),
        "stepper_vs_fast_gru_cell_max_abs_mv": float((reference - fast_path).abs().max()),
        "stepper_vs_summed_own_embedding_max_abs_mv": float((reference - own_path).abs().max()),
        "sequence_forward_vs_stepper_max_abs_mv": float((sequence - reference).abs().max()),
        "voltage_range_mv": [float(reference.min()), float(reference.max())],
    }


def _resample(values, source_dt, target_dt):
    from scipy.interpolate import interp1d

    values = np.asarray(values)
    source_time = np.arange(values.shape[-2], dtype=np.float64) * source_dt
    target_time = np.arange(0, source_time[-1] + 1e-12, target_dt)
    result = interp1d(source_time, values, axis=-2)(target_time)
    return result.astype(np.float32), target_time


class AxoSimMediumFlyVis:
    """Frozen AxoSim medium neurons of one cell type on the exact expanded FlyVis graph, 1 ms steps."""

    def __init__(self, network, *, checkpoint=DEFAULT_CHECKPOINT, cell, edge_event_gain, device,
                 target_override=None):
        model, saved = load_medium(checkpoint, device="cpu")
        if cell not in saved["cells"]:
            raise ValueError(f"{cell} is not a trained cell of the checkpoint")
        self.cell = cell
        self.cell_index = int(saved["cell_index"][cell])
        self.device = torch.device(device)
        self.core = SummedCore(model, self.cell_index, self.device)
        self.edge_event_gain = float(edge_event_gain)
        self.n_nodes = int(network.n_nodes)
        source = network._source_indices.detach().cpu().long()
        target = (
            network._target_indices.detach().cpu().long() if target_override is None
            else torch.as_tensor(np.asarray(target_override), dtype=torch.long, device="cpu")
        )
        weight = network._param_api().edges.weight.detach().cpu().float()
        self.weight_matrix = torch.sparse_coo_tensor(
            torch.stack([target, source]), weight, (self.n_nodes, self.n_nodes)
        ).coalesce().to_sparse_csr().to(self.device)
        self.input_index = torch.as_tensor(
            np.asarray(network.stimulus.input_index[:]).reshape(-1), dtype=torch.long, device=self.device
        )
        self.central_index = torch.as_tensor(
            np.asarray(network.connectome.central_cells_index[:]), dtype=torch.long, device=self.device
        )
        self.input_mask = torch.zeros(self.n_nodes, dtype=torch.bool, device=self.device)
        self.input_mask[self.input_index] = True

    # --- state -----------------------------------------------------------------------------------
    def initial_recurrent_state(self, batch=1):
        """Filter traces, GRU state and propagated activity of every cell, ``(cells * batch, ...)``."""
        traces, hidden = self.core.initial_state(self.n_nodes * batch)
        activity = torch.zeros(self.n_nodes, batch, device=self.device)
        return {"traces": traces, "hidden": hidden, "activity": activity, "batch": batch}

    @staticmethod
    def clone_state(state):
        return {
            "traces": state["traces"].clone(),
            "hidden": [None if h is None else h.clone() for h in state["hidden"]],
            "activity": state["activity"].clone(),
            "batch": state["batch"],
        }

    @torch.no_grad()
    def advance_ms(self, frame, state, return_spike=False):
        """Advance one ms. ``frame``: ``(batch, 721)`` luminance of this ms. Returns the new state;
        ``state["activity"]`` is then the normalized soma voltage of every cell, ``(cells, batch)``."""
        batch = state["batch"]
        frame = torch.as_tensor(frame, dtype=torch.float32, device=self.device).reshape(batch, 721)
        activity = state["activity"]
        activity[self.input_index] = frame.repeat(1, 8).T
        signed = torch.sparse.mm(self.weight_matrix, activity) * self.edge_event_gain
        signed = signed.reshape(-1)
        summed = self.core.summed_from_rates(signed.clamp(min=0), (-signed).clamp(min=0))
        stepped = self.core.step(summed, state["traces"], state["hidden"], return_spike=return_spike)
        voltage, traces, hidden = stepped[:3]
        activity = ((voltage.float() - VOLTAGE_OFFSET) / VOLTAGE_SCALE).view(self.n_nodes, batch)
        return {"traces": traces, "hidden": hidden, "activity": activity, "batch": batch,
                "excitatory_events_per_ms": signed.clamp(min=0), "inhibitory_events_per_ms": (-signed).clamp(min=0),
                **({"spike_logit": stepped[3].view(self.n_nodes, batch)} if return_spike else {})}

    # --- stimuli ---------------------------------------------------------------------------------
    @staticmethod
    def expand_state(state, batch):
        """Copies of a batch-1 state for ``batch`` independent continuations."""
        if state["batch"] != 1:
            raise ValueError("only a batch-1 state can be expanded")
        n = state["activity"].shape[0]

        def rows(values):
            return values.reshape(n, 1, -1).expand(n, batch, -1).reshape(n * batch, -1).clone()

        hidden = [None if h is None else rows(h[0])[None] for h in state["hidden"]]
        return {"traces": rows(state["traces"]), "hidden": hidden,
                "activity": state["activity"].expand(n, batch).clone(), "batch": batch}

    @torch.no_grad()
    def run_batch(self, stimuli, *, source_dt, target_dt=0.001, record_index=None, chunk=None,
                  native_every=None, share_prefix=True):
        """Run ``(batch, time, 721)`` stimuli from rest; responses are aligned to the source cadence.

        Returns the normalized activity of the central cells ``(batch, time, central)`` and, with
        ``record_index``, of the recorded cells; with ``native_every=k`` also the recorded cells at
        every k-th ms (the last ms of each k-ms block) and those times. Stimuli are run ``chunk`` at
        a time; a prefix that is identical in every stimulus (e.g. the gray lead-in) is simulated
        once and branched, which gives the same result as running every stimulus from rest.
        """
        stimuli = np.asarray(stimuli, dtype=np.float32)
        if stimuli.ndim != 3 or stimuli.shape[2] != 721:
            raise ValueError("Expected stimuli with shape (batch, time, 721)")
        if abs(target_dt - 0.001) > 1e-12:
            raise ValueError("The medium model steps at 1 ms")
        count = stimuli.shape[0]
        chunk = count if chunk is None else int(chunk)
        resampled, target_time = _resample(stimuli, source_dt, target_dt)
        steps = resampled.shape[1]
        prefix = 0
        if share_prefix and count > 1:
            same = (resampled == resampled[:1]).all(axis=(0, 2))
            prefix = steps if same.all() else int(np.argmin(same))
        record = (self.central_index if record_index is None else torch.cat([
            self.central_index,
            torch.as_tensor(np.asarray(record_index), dtype=torch.long, device=self.device)]))
        # The voltage of step t is read in the ms of its inputs.
        source_time = np.arange(stimuli.shape[1], dtype=np.float64) * source_dt
        index = np.clip(np.round(source_time / target_dt).astype(int), 0, steps - 1)
        native_steps = (np.arange(native_every - 1, steps, native_every) if native_every
                        else np.zeros(0, dtype=int))
        kept = np.union1d(index, native_steps)
        slot = np.full(steps, -1)
        slot[kept] = np.arange(len(kept))
        recorded = torch.empty(len(kept), len(record), count, device=self.device)
        stim = torch.as_tensor(resampled, device=self.device)
        start = self.initial_recurrent_state(1)
        for step in range(prefix):
            start = self.advance_ms(stim[:1, step], start)
            if slot[step] >= 0:
                recorded[slot[step]] = start["activity"].index_select(0, record).expand(-1, count)
        for first in range(0, count, chunk):
            last = min(count, first + chunk)
            state = (self.expand_state(start, last - first) if prefix
                     else self.initial_recurrent_state(last - first))
            for step in range(prefix, steps):
                state = self.advance_ms(stim[first:last, step], state)
                if slot[step] >= 0:
                    recorded[slot[step], :, first:last] = state["activity"].index_select(0, record)
            if not torch.isfinite(state["activity"]).all():
                raise RuntimeError("Nonfinite AxoSim medium visual-circuit state")
            del state
        recorded = recorded.permute(2, 0, 1).cpu().numpy()  # (batch, kept steps, cells)
        central_count = len(self.central_index)
        central = recorded[:, slot[index], :central_count]
        if record_index is None:
            return central
        aligned = recorded[:, slot[index], central_count:]
        if native_every:
            return central, aligned, recorded[:, slot[native_steps], central_count:], target_time[native_steps]
        return central, aligned

    def run_stimulus(self, stimulus, *, source_dt, target_dt=0.001, record_index=None):
        """Single-stimulus interface of the first-generation adapter."""
        result = self.run_batch(np.asarray(stimulus)[None], source_dt=source_dt, target_dt=target_dt,
                                record_index=record_index)
        if record_index is None:
            return result[0]
        aligned, rec = result
        return aligned[0], rec[0]


def retry_on_oom(function, *args, attempts=60, wait_seconds=20, **kwargs):
    """Call ``function``, waiting and retrying while the shared GPU is out of memory."""
    import time

    for attempt in range(attempts):
        try:
            return function(*args, **kwargs)
        except (torch.OutOfMemoryError, torch.AcceleratorError) as error:
            if "out of memory" not in str(error) or attempt == attempts - 1:
                raise
            print(f"CUDA out of memory (attempt {attempt + 1}); retrying in {wait_seconds} s", flush=True)
            torch.cuda.empty_cache()
            time.sleep(wait_seconds)


def run_moving_edge_protocol(*, config, root, output, checkpoint=DEFAULT_CHECKPOINT, device="cuda", chunk=6,
                             cells=None, tag="a", calibrate_only=False):
    """The first-generation calibration and video gate (``vision_axosim.run_experiment``) for the
    medium model: every trained cell crossed with every gain, selected by mean training-angle peak
    tuning correlation, then held-out metrics, the retinotopy-scramble control and constant gray."""
    import json
    import os
    import time

    from .vision_axosim import (
        _dataset, _full_metrics, _peak_tuning_correlations, _replace_responses,
        _spatial_target_control, _tensor_sha256,
    )
    from .vision_reference import PRETRAINED_ZIP_SHA256
    from .vision_reference import _sha256 as _file_sha256

    config = Path(config)
    contract = json.loads(config.read_text())
    os.environ["FLYVIS_ROOT_DIR"] = str(Path(root).resolve())
    from flyvis import results_dir, root_dir
    from flyvis.network import NetworkView

    archive = Path(root_dir) / "results_pretrained_models.zip"
    if not archive.exists() or _file_sha256(archive) != PRETRAINED_ZIP_SHA256:
        raise ValueError("FlyVis pretrained archive differs from the frozen protocol")
    view = NetworkView(results_dir / contract["flyvis_network"])
    network = view.init_network("best")
    protocol = contract["protocol"]
    source_dt, target_dt = protocol["source_dt_seconds"], protocol["axosim_dt_seconds"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    def run(runtime, stimuli):
        return retry_on_oom(runtime.run_batch, stimuli, source_dt=source_dt, target_dt=target_dt, chunk=chunk)

    training_dataset = _dataset(contract, protocol["training_angles_deg"])
    training_reference = view.moving_edge_responses(training_dataset)
    training_stimuli = training_reference.stimulus.values[:, :, 0, :]
    log = output / f"candidate-search-{tag}.jsonl"

    def finished():
        done = {}
        for path in sorted(output.glob("candidate-search-*.jsonl")):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                done[(row["cell"], row["edge_event_gain"])] = row
        return done

    done = finished()
    calibration = contract["calibration"]
    grid = [(cell, gain) for cell in calibration["cells"] for gain in calibration["edge_event_gains"]]
    for cell in calibration["cells"]:
        if cells is not None and cell not in cells:
            continue
        for gain in calibration["edge_event_gains"]:
            if (cell, gain) in done or (cell, gain) in finished():
                continue
            t0 = time.monotonic()
            runtime = AxoSimMediumFlyVis(network, checkpoint=checkpoint, cell=cell, edge_event_gain=gain,
                                         device=device)
            values = run(runtime, training_stimuli)
            candidate = _replace_responses(training_reference, values, label=f"AxoSim medium {cell}, gain {gain}")
            score = _peak_tuning_correlations(training_reference, candidate,
                                              angles=protocol["training_angles_deg"])
            row = {"cell": cell, "edge_event_gain": gain, "training_peak_tuning_correlation": score,
                   "seconds": time.monotonic() - t0}
            with log.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            del runtime
            torch.cuda.empty_cache()
    if calibrate_only:
        return None
    while not all(key in finished() for key in grid):  # candidates of a parallel calibration process
        time.sleep(30)
    done = finished()
    candidates = [done[key] for key in grid]
    selected = max(candidates, key=lambda row: row["training_peak_tuning_correlation"]["mean"])
    print(json.dumps({"selected": selected}), flush=True)

    full_dataset = _dataset(contract, protocol["angles_deg"])
    full_reference = view.moving_edge_responses(full_dataset)
    full_stimuli = full_reference.stimulus.values[:, :, 0, :]
    runtime = AxoSimMediumFlyVis(network, checkpoint=checkpoint, cell=selected["cell"],
                                 edge_event_gain=selected["edge_event_gain"], device=device)
    selected_values = run(runtime, full_stimuli)
    selected_dataset = _replace_responses(full_reference, selected_values, label="selected frozen AxoSim medium arm")
    selected_metrics = _full_metrics(full_reference, selected_dataset, protocol["held_out_angles_deg"])
    print(json.dumps({"selected_metrics": selected_metrics}), flush=True)

    target_control = _spatial_target_control(
        network._target_indices.detach().cpu().numpy(), network.connectome.edges.target_type[:],
        seed=contract["control_seed"])
    control_runtime = AxoSimMediumFlyVis(network, checkpoint=checkpoint, cell=selected["cell"],
                                         edge_event_gain=selected["edge_event_gain"], device=device,
                                         target_override=target_control)
    control_values = run(control_runtime, full_stimuli)
    control_dataset = _replace_responses(full_reference, control_values,
                                         label="within-type target permutation control")
    control_metrics = _full_metrics(full_reference, control_dataset, protocol["held_out_angles_deg"])
    del control_runtime

    gray = np.full_like(full_stimuli[:1], 0.5)
    gray_values = run(runtime, gray)[0]
    after_warmup = gray_values[int(1 / source_dt):]
    peak_to_peak = np.ptp(after_warmup, axis=0)
    central_types = full_reference.cell_type.values.astype(str)
    maximum_index = int(np.argmax(peak_to_peak))
    gray_modulation = {
        "warmup_excluded_seconds": 1.0,
        "maximum_central_peak_to_peak": float(peak_to_peak[maximum_index]),
        "maximum_modulation_cell_type": str(central_types[maximum_index]),
        "median_central_standard_deviation": float(np.median(np.std(after_warmup, axis=0))),
        "T4c_peak_to_peak": float(peak_to_peak[np.flatnonzero(central_types == "T4c")[0]]),
    }
    gate = contract["video_gate"]
    mean_held_out = selected_metrics["held_out_peak_tuning_correlation"]["mean"]
    control_mean = control_metrics["held_out_peak_tuning_correlation"]["mean"]
    checks = {
        "positive_mean_held_out_tuning": mean_held_out > gate["minimum_mean_held_out_t4_t5_correlation"],
        "T4c_direction_within_tolerance": (
            selected_metrics["T4c_preferred_direction_error_deg"] <= gate["maximum_t4c_preferred_direction_error_deg"]),
        "spatial_control_reduces_primary_metric": control_mean < mean_held_out,
    }
    report = {
        "status": "complete",
        "scope": "frozen pretrained AxoSim medium substitution in the full FlyVis visual circuit, 1 ms graph steps",
        "claim_boundary": "visual-circuit model substitution; not validated fly electrophysiology",
        "config": str(config),
        "axosim_checkpoint_sha256": _sha256(checkpoint),
        "flyvis_pretrained_archive_sha256": _file_sha256(archive),
        "graph": {
            "nodes": network.n_nodes,
            "edges": network.n_edges,
            "expanded_graph_sha256": _tensor_sha256(
                network._source_indices.cpu().numpy(), network._target_indices.cpu().numpy(),
                network._param_api().edges.weight.detach().cpu().numpy()),
        },
        "candidate_count": len(candidates),
        "selected": selected,
        "selected_metrics": selected_metrics,
        "spatial_control_metrics": control_metrics,
        "constant_gray_control": gray_modulation,
        "video_gate_checks": checks,
        "video_gate_passed": all(checks.values()),
        "wall_seconds": time.monotonic() - started,
    }
    (output / "candidate-search.json").write_text(json.dumps(candidates, indent=2) + "\n")
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        output / "selected-responses.npz", axosim=selected_values, spatial_control=control_values,
        flyvis=full_reference.responses.values[0], constant_gray=gray_values, stimulus=full_stimuli,
        angles=full_reference.angle.values, intensities=full_reference.intensity.values,
        time=full_reference.time.values, cell_types=full_reference.cell_type.values)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify-summed-path")
    verify.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    verify.add_argument("--output", type=Path, required=True)
    verify.add_argument("--device", default="cuda")
    calibrate = sub.add_parser("moving-edge")
    calibrate.add_argument("--config", type=Path, required=True)
    calibrate.add_argument("--root", type=Path, required=True)
    calibrate.add_argument("--output", type=Path, required=True)
    calibrate.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    calibrate.add_argument("--device", default="cuda")
    calibrate.add_argument("--chunk", type=int, default=6)
    calibrate.add_argument("--cells", nargs="*", default=None, help="calibrate only these cells")
    calibrate.add_argument("--tag", default="a", help="name of this process's candidate log")
    calibrate.add_argument("--calibrate-only", action="store_true")
    args = parser.parse_args()
    if args.command == "verify-summed-path":
        model, saved = load_medium(args.checkpoint)
        result = {"checkpoint_sha256": _sha256(args.checkpoint)}
        for cell in saved["cells"]:
            result[cell] = verify_summed_path(model, saved["cell_index"][cell], rows=32, steps=300,
                                              device=args.device)
            print(cell, json.dumps(result[cell]), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    else:
        run_moving_edge_protocol(config=args.config, root=args.root, output=args.output,
                                 checkpoint=args.checkpoint, device=args.device, chunk=args.chunk,
                                 cells=args.cells, tag=args.tag, calibrate_only=args.calibrate_only)


if __name__ == "__main__":
    main()
