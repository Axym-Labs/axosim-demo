"""Runtime export and batched simulator for the in-browser connectome demo with the small AxoSim model.

The demo runs the second-generation small AxoSim model on the exact expanded FlyVis graph, one graph step
per millisecond, as ``vision_medium.AxoSimMediumFlyVis`` does: every cell transmits ``(V + 67.7) / 10``,
retinal cells transmit the clamped luminance, and the signed input ``s`` of a target is read as expected
excitatory (``max(s, 0)``) and inhibitory (``max(-s, 0)``) events per ms on its 639 sites. Because every cell
is the same trained cell and its input is two scalars, the model's site rows, site map, cell embedding and
the layer-norm affine maps fold into a few fixed vectors and matrices (``fold_small``). Per free cell the
state is the 32 GRU values, the 64 synaptic filter traces and the transmitted activity.

``SmallSimulator`` advances many independent circuits (images, perturbation branches) at once with the
arithmetic the browser uses: a CSR graph product and, per (cell, circuit) row, one fused neuron update
(a CUDA kernel, ``small_kernel``; plain torch elsewhere). ``verify_against_reference`` checks it against the
unfolded port. The demo's analysis cadence is kept: a 4 ms sample is the activity after the last ms of
its 4 ms, and a block is four samples (16 ms).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/browser_demo_small.json"
INPUT_TYPES = 8
COLUMNS = 721
SAMPLE_MS = 4
BLOCK_SAMPLES = 4
BLOCK_MS = SAMPLE_MS * BLOCK_SAMPLES
WIDTH = 32
TRACES = 64
LN_EPS = 1e-5
# Free recurrent state per cell, in the order the perturbation and sigma buffers use.
STATE_PARTS = (("h", WIDTH), ("tr", TRACES), ("act", 1))
STATE_SIZE = sum(size for _, size in STATE_PARTS)


def load_small_runtime(*, config=DEFAULT_CONFIG, device="cuda"):
    """The unfolded reference port, the FlyVis network and the demo contract."""
    from .vision_medium import AxoSimMediumFlyVis

    contract = json.loads(Path(config).read_text())
    vision = json.loads((ROOT / contract["vision_config"]).read_text())
    selected = json.loads((ROOT / contract["scored_summary"]).read_text())["selected"]
    os.environ["FLYVIS_ROOT_DIR"] = str((ROOT / contract.get("flyvis_root", "data/flyvis")).resolve())
    from flyvis import results_dir
    from flyvis.network import NetworkView

    network = NetworkView(results_dir / vision["flyvis_network"]).init_network("best")
    reference = AxoSimMediumFlyVis(
        network,
        checkpoint=ROOT / contract["checkpoint"],
        cell=selected["cell"],
        edge_event_gain=selected["edge_event_gain"],
        device=device,
    )
    return reference, network, contract


@torch.no_grad()
def fold_small(core):
    """Fold the trained cell of a ``SummedCore`` into the per-ms update the browser runs.

    With ``e = max(s, 0)``, ``i = max(-s, 0)``, filter traces ``tr`` (64) and GRU state ``h`` (32)::

        tr' = keep * tr + e Fe - i Fi
        x   = e De - i Di + shift + Wf tr'
        n   = (x - mean x) / sqrt(var x + eps)                       (layer norm, affine folded)
        r, z = sigmoid(Wih n + bih + Whh h + bhh) (first two thirds)
        c   = tanh((Wih n + bih)_3 + r * (Whh h + bhh)_3)
        h'  = (1 - z) c + z h
        q   = [x + h', x];  a' = wv . (q - mean q) / sqrt(var q + eps) + bv
    """
    model = core.model
    c = model.config
    assert c.site_rank and c.synaptic_filters and c.filter_width and c.readout_input and len(model.blocks) == 1
    assert c.width == WIDTH and c.synaptic_filters * c.filter_width == TRACES and not c.input_mlp

    def f64(value):
        return value.detach().double().cpu()

    site_map = f64(model.site_map.weight)
    excitatory = site_map @ f64(core.excitatory_row)
    inhibitory = site_map @ f64(core.inhibitory_row)
    keep = f64(core.keep)
    gain = f64(core.gain).flatten()
    shift = f64(core.shift).flatten()
    block = model.blocks[0]
    rnn = block.mixer.rnn
    w_ih, b_ih = f64(rnn.weight_ih_l0), f64(rnn.bias_ih_l0)
    w_v = f64(model.readout.weight[1])
    folded = {
        "keep": keep,
        "Fe": (1 - keep) * excitatory[WIDTH:],
        "Fi": (1 - keep) * inhibitory[WIDTH:],
        "De": gain * excitatory[:WIDTH],
        "Di": gain * inhibitory[:WIDTH],
        "shift": shift,
        "Wf": gain[:, None] * f64(model.from_filters.weight),
        "Wih": w_ih * f64(block.norm.weight)[None, :],
        "bih": b_ih + w_ih @ f64(block.norm.bias),
        "Whh": f64(rnn.weight_hh_l0),
        "bhh": f64(rnn.bias_hh_l0),
        "wv": w_v * f64(model.norm.weight),
        "bv": (w_v * f64(model.norm.bias)).sum() + f64(model.readout.bias[1]),
    }
    return {name: value.float().numpy().reshape(-1) if value.dim() == 0 else value.float().numpy()
            for name, value in folded.items()}


def graph_csr(network, gain):
    """Incoming-edge CSR sorted by (target, source), weights times the event gain, uint16 weight table."""
    source = network._source_indices.detach().cpu().numpy().astype(np.int64)
    target = network._target_indices.detach().cpu().numpy().astype(np.int64)
    weight = network._param_api().edges.weight.detach().cpu().numpy().astype(np.float32) * np.float32(gain)
    order = np.lexsort((source, target))
    source, target, weight = source[order], target[order], weight[order]
    row_ptr = np.zeros(int(network.n_nodes) + 1, dtype=np.int64)
    np.add.at(row_ptr, target + 1, 1)
    row_ptr = np.cumsum(row_ptr)
    table, weight_index = np.unique(weight, return_inverse=True)
    if len(table) > 65535:
        raise ValueError("Edge weights do not fit a uint16 lookup table")
    return {
        "row_ptr": row_ptr.astype(np.int32),
        "col": source.astype(np.int32),
        "weight_index": weight_index.astype(np.uint16),
        "weight_table": table.astype(np.float32),
    }


def record_index(network, layers):
    return np.concatenate(
        [np.asarray(getattr(network.connectome.nodes.layer_index, name)[:]) for name in layers]
    ).astype(np.int64)


def retinal_lattice(network):
    """Normalized L1 column coordinates, identical to the natural-film sampler."""
    first = np.asarray(network.connectome.nodes.layer_index.L1[:])
    u = np.asarray(network.connectome.nodes.u[:])[first].astype(np.float64)
    v = np.asarray(network.connectome.nodes.v[:])[first].astype(np.float64)
    x = u + v / 2
    y = v * math.sqrt(3) / 2
    return x / np.max(np.abs(x)), y / np.max(np.abs(y))


# ---------------------------------------------------------------------------------------- simulator


class SmallSimulator:
    """B independent copies of the circuit (images, perturbation branches).

    State: ``h`` (32, F*B) and ``tr`` (64, F*B) in a structure-of-arrays layout, free-cell rows ordered
    (cell, copy), and ``act`` (N, B), the transmitted activity of every cell. On CUDA every ms is one CSR
    gather and one fused neuron kernel (``small_kernel``); elsewhere the same update runs in plain torch.
    """

    def __init__(self, reference, network, contract, *, device="cuda", fused=None, threads=256):
        self.device = torch.device(device)
        self.contract = contract
        self.n = int(network.n_nodes)
        self.inputs = int(reference.input_index.numel())
        if not torch.equal(reference.input_index.cpu(), torch.arange(self.inputs, device="cpu")) or self.inputs != COLUMNS * INPUT_TYPES:
            raise ValueError("Expected the photoreceptor inputs to occupy the first indices")
        self.free = self.n - self.inputs
        self.gain = float(reference.edge_event_gain)
        self.graph = graph_csr(network, self.gain)
        weights = self.graph["weight_table"][self.graph["weight_index"]]
        self.row_ptr = torch.as_tensor(self.graph["row_ptr"], device=self.device)
        self.col = torch.as_tensor(self.graph["col"], device=self.device)
        self.weights = torch.as_tensor(weights, device=self.device)
        self.folded = fold_small(reference.core)
        self.p = {name: torch.as_tensor(value, device=self.device) for name, value in self.folded.items()}
        self.bv = float(self.folded["bv"][0])
        self.record = torch.as_tensor(record_index(network, contract["record_layers"]), device=self.device)
        self.fused = (self.device.type == "cuda") if fused is None else bool(fused)
        self.threads = threads
        self.column_of_input = torch.arange(self.inputs, device=self.device) % COLUMNS
        if self.fused:
            from . import small_kernel

            self.kernel = small_kernel.module()
            p = self.p
            misc = torch.tensor([self.bv, float(p["wv"].double().sum())], device=self.device)
            self.kernel.set_constants(*(p[k].contiguous() for k in (
                "keep", "Fe", "Fi", "De", "Di", "shift", "Wf", "Wih", "bih", "Whh", "bhh", "wv")), misc)
        else:
            self.matrix = torch.sparse_csr_tensor(
                self.row_ptr.long(), self.col.long(), self.weights, size=(self.n, self.n))
        self._signed = None

    # --- state ---------------------------------------------------------------------------------------
    def zeros(self, batch):
        return {
            "h": torch.zeros(WIDTH, self.free * batch, device=self.device),
            "tr": torch.zeros(TRACES, self.free * batch, device=self.device),
            "act": torch.zeros(self.n, batch, device=self.device),
            "batch": batch,
        }

    @staticmethod
    def clone(state):
        return {key: value.clone() if torch.is_tensor(value) else value for key, value in state.items()}

    def repeat(self, state, times):
        """``times`` copies of every circuit, ordered (copy, circuit) along the batch."""
        batch, free = state["batch"], self.free

        def rows(value):
            width = value.shape[0]
            return value.view(width, free, 1, batch).expand(width, free, times, batch).reshape(width, -1).clone()

        return {
            "h": rows(state["h"]),
            "tr": rows(state["tr"]),
            "act": state["act"][:, None, :].expand(self.n, times, batch).reshape(self.n, times * batch).clone(),
            "batch": times * batch,
        }

    def free_state(self, state):
        """(F, B, 97) copy of the free recurrent state: GRU values, filter traces, activity."""
        batch, free = state["batch"], self.free
        return torch.cat(
            [state["h"].view(WIDTH, free, batch).permute(1, 2, 0), state["tr"].view(TRACES, free, batch).permute(1, 2, 0),
             state["act"][self.inputs:, :, None]], dim=-1)

    def add_free(self, state, delta):
        """Add a (F, B, 97) displacement to the free recurrent state in place."""
        batch, free = state["batch"], self.free
        state["h"].view(WIDTH, free, batch).add_(delta[..., :WIDTH].permute(2, 0, 1))
        state["tr"].view(TRACES, free, batch).add_(delta[..., WIDTH:WIDTH + TRACES].permute(2, 0, 1))
        state["act"][self.inputs:].add_(delta[..., -1])

    # --- stepping ------------------------------------------------------------------------------------
    def clamp(self, frame, state):
        """Clamp the photoreceptors to ``frame`` (B, 721)."""
        state["act"][: self.inputs] = frame.T[self.column_of_input]

    def signed_input(self, state):
        """Signed input of every free row, ``(F*B,)``, rows ordered (cell, copy)."""
        batch = state["batch"]
        if not self.fused:
            return (self.matrix @ state["act"])[self.inputs:].reshape(-1)
        if self._signed is None or self._signed.numel() != self.free * batch:
            self._signed = torch.empty(self.free * batch, device=self.device)
        self.kernel.gather(self.row_ptr, self.col, self.weights, state["act"], self._signed, self.inputs, self.free, batch)
        return self._signed

    def neuron(self, signed, state):
        """One ms of every free row from its signed input (folded update, ``fold_small``)."""
        if self.fused:
            self.kernel.neuron(signed, state["h"], state["tr"], state["act"][self.inputs:], self.threads)
            return
        p = self.p
        e = signed.clamp(min=0)[:, None]
        i = (-signed).clamp(min=0)[:, None]
        tr = p["keep"] * state["tr"].T + e * p["Fe"] - i * p["Fi"]
        x = tr @ p["Wf"].T + e * p["De"] - i * p["Di"] + p["shift"]
        xc = x - x.mean(-1, keepdim=True)
        nx = xc / torch.sqrt((xc * xc).mean(-1, keepdim=True) + LN_EPS)
        gi = nx @ p["Wih"].T + p["bih"]
        h_old = state["h"].T
        gh = h_old @ p["Whh"].T + p["bhh"]
        reset = torch.sigmoid(gi[:, :WIDTH] + gh[:, :WIDTH])
        update = torch.sigmoid(gi[:, WIDTH:2 * WIDTH] + gh[:, WIDTH:2 * WIDTH])
        cand = torch.tanh(gi[:, 2 * WIDTH:] + reset * gh[:, 2 * WIDTH:])
        h = (1 - update) * cand + update * h_old
        q = torch.cat([x + h, x], -1)
        qc = q - q.mean(-1, keepdim=True)
        a = (qc @ p["wv"]) / torch.sqrt((qc * qc).mean(-1) + LN_EPS) + self.bv
        state["h"].copy_(h.T)
        state["tr"].copy_(tr.T)
        state["act"][self.inputs:] = a.view(self.free, -1)

    @torch.no_grad()
    def step_ms(self, state):
        """One ms with the photoreceptors as currently clamped."""
        self.neuron(self.signed_input(state), state)

    @torch.no_grad()
    def step_block(self, stimulus, state, out=None):
        """Advance one 16 ms block. ``stimulus``: (B, 721) held for the block, or (B, 16, 721) per ms.
        Returns the recorded activity at the end of each 4 ms sample, (B, 4, R)."""
        batch = state["batch"]
        recorded = out if out is not None else torch.empty(batch, BLOCK_SAMPLES, len(self.record), device=self.device)
        held = stimulus.dim() == 2
        if held:
            self.clamp(stimulus, state)
        for ms in range(BLOCK_MS):
            if not held:
                self.clamp(stimulus[:, ms], state)
            self.step_ms(state)
            if ms % SAMPLE_MS == SAMPLE_MS - 1:
                recorded[:, ms // SAMPLE_MS] = state["act"].index_select(0, self.record).T
        return recorded


# ------------------------------------------------------------------------------------- verification


@torch.no_grad()
def verify_against_reference(*, config=DEFAULT_CONFIG, ms=400, batch=2, seed=0, device="cuda"):
    """Folded torch and fused kernel against the unfolded port (``AxoSimMediumFlyVis.advance_ms``) on
    random retinal input, every ms; maximum absolute differences of the free cells' activity and state."""
    reference, network, contract = load_small_runtime(config=config, device=device)
    sims = {"folded_torch": SmallSimulator(reference, network, contract, device=device, fused=False)}
    if torch.device(device).type == "cuda":
        sims["fused_cuda_kernel"] = SmallSimulator(reference, network, contract, device=device, fused=True)
    rng = np.random.default_rng(seed)
    frames = torch.as_tensor(np.clip(0.5 + 0.15 * rng.standard_normal((ms, batch, COLUMNS)), 0, 1).astype(np.float32),
                             device=device)
    ref_state = reference.initial_recurrent_state(batch)
    states = {name: sim.zeros(batch) for name, sim in sims.items()}
    inputs = sims["folded_torch"].inputs
    worst = {name: {"activity": 0.0, "voltage_mv": 0.0, "gru_state": 0.0, "traces": 0.0} for name in sims}
    scale = 0.0
    for t in range(ms):
        ref_state = reference.advance_ms(frames[t], ref_state)
        ref_act = ref_state["activity"][inputs:]
        ref_h = ref_state["hidden"][0][0].view(reference.n_nodes, batch, WIDTH)[inputs:]
        ref_tr = ref_state["traces"].view(reference.n_nodes, batch, TRACES)[inputs:]
        scale = max(scale, float(ref_act.abs().max()))
        for name, sim in sims.items():
            state = states[name]
            sim.clamp(frames[t], state)
            sim.step_ms(state)
            act = state["act"][inputs:]
            w = worst[name]
            w["activity"] = max(w["activity"], float((act - ref_act).abs().max()))
            w["voltage_mv"] = 10 * w["activity"]
            free = sim.free_state(state)
            w["gru_state"] = max(w["gru_state"], float((free[..., :WIDTH] - ref_h).abs().max()))
            w["traces"] = max(w["traces"], float((free[..., WIDTH:WIDTH + TRACES] - ref_tr).abs().max()))
    return {"ms": ms, "batch": batch, "activity_scale": scale, "max_abs_difference": worst}


def export_runtime(output, *, config=DEFAULT_CONFIG, device="cuda"):
    """Write the browser runtime: graph CSR binaries plus a JSON descriptor with the folded model."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reference, network, contract = load_small_runtime(config=config, device=device)
    graph = graph_csr(network, reference.edge_event_gain)
    files = {}
    for name in ("row_ptr", "col", "weight_index", "weight_table"):
        path = output / f"graph-{name.replace('_', '-')}.bin"
        array = graph[name]
        path.write_bytes(array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes())
        files[name] = {"path": path.name, "dtype": str(array.dtype), "length": int(array.size)}
    lattice_x, lattice_y = retinal_lattice(network)
    folded = fold_small(reference.core)
    descriptor = {
        "model_name": "AxoSim small",
        "cell": reference.cell,
        "edge_event_gain": reference.edge_event_gain,
        "nodes": int(network.n_nodes),
        "edges": len(graph["col"]),
        "input_cells": int(reference.input_index.numel()),
        "columns": COLUMNS,
        "step_ms": 1,
        "sample_ms": SAMPLE_MS,
        "state_parts": [list(part) for part in STATE_PARTS],
        "record_layers": contract["record_layers"],
        "record_index": record_index(network, contract["record_layers"]).tolist(),
        "lattice_x": np.round(lattice_x, 7).tolist(),
        "lattice_y": np.round(lattice_y, 7).tolist(),
        "stimulus": contract["stimulus"],
        "image_protocol": contract["image_protocol"],
        "model": {name: value.astype(np.float64).tolist() for name, value in folded.items()},
        "voltage_transform": {"scale": 10.0, "offset_mv": -67.7},
        "files": files,
    }
    (output / "runtime.json").write_text(json.dumps(descriptor, separators=(",", ":")))
    return {"output": str(output), "edges": descriptor["edges"], "files": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--ms", type=int, default=400)
    verify.add_argument("--output", type=Path)
    export = sub.add_parser("export")
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "verify":
        result = verify_against_reference(ms=args.ms)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
    else:
        result = export_runtime(args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
