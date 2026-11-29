# AxoSim natural-vision geometry

This fork of [NeuroMechFly / FlyGym](https://github.com/NeLy-EPFL/flygym) runs a frozen pretrained AxoSim neuron model on the exact expanded FlyVis visual-circuit graph. The current demonstration measures neural responses directly; it contains no gait controller, steering rule, replay, behavior state machine, motor decoder, or simulated behavioral claim.

The two-minute film and interpretability results are published in [Finding Visual Dynamics in a Simulated Fly Brain](https://axym.org/work/axosim-fly-geometry/).

## Current result

The current display cohort contains **1,000 natural photographs**—500 from ImageNet-1k and 500 licensed research-grade iNaturalist observations spanning 494 species. Each moves in 12 known directions across the 721-column fly retinal lattice, producing 12,000 trials. Every trial runs the full 45,669-cell / 1,513,231-edge graph and records all 5,768 T4a–d and T5a–d neurons. Every neuron is the medium AxoSim model (second generation), stepped every millisecond; it outputs soma membrane voltage in millivolts.

<!-- AUTHOR DECISION (AxoSim medium, 2026-11-29): with the medium model the development-only CV prefers per-class quantiles (0.323) over the frozen mean and standard deviation (0.215); the frozen representation was kept as preregistered. The display set is partial (see recording-summary.json). -->
The scientific score remains isolated to the original frozen 60-photograph cohort: 48 development photographs and 12 final photographs. The other 940 photographs affect the unsupervised display geometry only. The scored analysis removes each photograph's angle-averaged response. A development-only, six-fold grouped comparison selected the spatial mean and standard deviation within each anatomically named T4/T5 class over alternatives including a PCA of all retinal positions. Twelve additional photographs were then opened as a final test set:

- 12-way held-out balanced accuracy: **0.2361** (chance **0.0833**; image-bootstrap 95% interval **[0.1736, 0.3125]**)
- circular mean absolute error: **62.3°** (image-bootstrap 95% interval **[51.5°, 73.5°]**)
- within-image label-permutation test: **p = 0.00050**
- learned 10D distance correlation on held-out-image pairs: **r = 0.102**
- first circular harmonic: **52.2%** of direction-modulated power

The accuracy is one-of-12 optic-flow direction decoding on 144 trials from photographs absent from representation selection and decoder training. The distance correlation compares pairwise distance in the learned neural space with true circular motion-angle separation on those held-out photographs. It asks whether nearby directions have nearby neural states. Neither score measures image classification, taxonomy, behavior, or calibrated fly electrophysiology.

The claim gate passed. These numbers establish generalization of a direction signal to unseen natural photographs in this frozen substituted circuit. They do not establish calibrated fly electrophysiology, object recognition, behavior, or a learned phylogeny.

## Figure and video suite

The static suite reconstructs the individual figure compositions from Goodfire's [Finding the Tree of Life in Evo 2](https://www.goodfire.com/research/phylogeny-manifold) at their original pixel dimensions: the radial tree, sampling schematic, three-card UMAP, nearest-neighbor construction, two-panel distance card, three-panel held-out subspace card, residual card, statistic card, and raw/learned 3D views. The implementation uses Tectonic, TikZ and PGFPlots with Inter; it does not use Matplotlib. Every figure is retained as an editable `.tex` source, vector PDF and raster preview.

All 12,000 voltage samples fit the display embeddings. A six-setting sweep selected the raw-activation UMAP at 90 neighbors / 0.40 minimum distance for trustworthiness and canvas coverage. A follow-up sweep selected the learned motion-space UMAP at 60 neighbors / 0.02 minimum distance with spectral initialization for coherent circular topology while retaining high local trustworthiness. The TikZ figures retain enough deterministically sampled points to show the density of both manifolds. The raw view shows the natural-image activation manifold; the learned view forms a clear cyclic motion manifold instead of the earlier centered-voltage noise cloud. The semantic substitutions are image labels for biological clades, optic-flow angle for phylogenetic distance, whole-image holdouts for clade holdouts, and AxoSim soma voltage for hidden activation. The tree documents ImageNet WordNet and iNaturalist taxonomic labels only; no neural fit or score uses it.

The retinotopic voltage fields and circular-harmonic figure adapt the natural-image and curve-response ideas in Goodfire's [Uncovering Neural Geometry in Vision Models](https://www.goodfire.com/research/bsf-vision). All plotted neural values derive from persisted AxoSim voltages. Goodfire's rotating 3D GIFs are represented as fixed-camera vector frames because presentation rotation was explicitly rejected.

<!-- AUTHOR DECISION (AxoSim medium): this paragraph describes the first-generation two-minute film (natural_manifold_spatial.json), which was not rerun. The article's film v4 rerun with the medium model fails its held-still dynamics gate: amplitude ratios 0.241/0.335/0.605, peak frequencies 0.67-2.0 Hz with drift up to 1.33 Hz; the 62.67 and 3.33 Hz modes are gone. -->
The two-minute neural-state film contains 24 five-second image intervals: twelve naturalistic images sampled from the pinned woodland, ocean and city footage plus a public-domain apple, and twelve public-domain images carried on the Voyager Golden Record. It opens with the apple, one Voyager image and two natural scenes, then alternates three-image Voyager and natural-scene batches. ImageNet is not used in the film. Every interval holds for four seconds and uses its final second for smoothstep RGB interpolation with symmetric blur. Every generated source frame passes through AxoSim before rendering, keeping the visible stimulus and neural state time-aligned.

The film records 2,884 L1, Mi1, T4c and T5c cells, places the stimulus full frame, and shows a fixed-camera 3D UMAP of the population state. A short causal trail follows the current response. No activity field is drawn over the source imagery. The only in-frame text is the unoutlined white Inter title `AxoSim - Axym Labs`, right-aligned beneath the state space; the presentation has no camera rotation or activity blinking. One continuous 121-second AxoSim run supplies every displayed state, with overlapping context windows that prevent neural resets at visible boundaries. A held-out temporal-block classifier separates the 24 stimulus intervals at **1.000** balanced accuracy versus **0.0806** for the time-matched continuous mean-gray control (nominal chance **0.0417**). Across 23 cross-image transitions, the median transition-to-post-transition distance from the late recurrent orbit decreases by a factor of **2.17**. In the steady portion of all 24 intervals, peak-frequency drift between consecutive 1.5-second windows is **0 Hz**, and oscillation-amplitude ratios range from **0.909 to 1.302**. These measurements support a stable oscillatory trajectory; establishing a limit-cycle attractor requires perturbation-and-return validation.

<!-- AUTHOR DECISION (AxoSim medium): both return gates pass (0.10σ: median 0, upper bound 0.0173; 0.25σ: median 0.0238, upper bound 0.0312), but with the film's held-still oscillation decaying the limit-cycle interpretation needs review. -->
The perturbation-and-return experiment now provides that validation within the substituted model. It displaces all **10,254,557 free recurrent-state variables**—128 GRU state values, 128 synaptic filter traces and one propagated activity value for each of 39,901 unclamped recurrent cells—and measures phase-insensitive distance to the pre-perturbation orbit against a matched unperturbed continuation. Across six constant images, the **0.10σ** displacement returns in **30/30** trials and the **0.25σ** displacement returns in **30/30** trials. Both preregistered gates pass, establishing evidence for input-dependent limit cycles in the full recurrent state.

The first full-spatial representation is preserved as a negative development result. Its final-image classifier scored 0.0417 balanced accuracy and its raw nearest-neighbor geometry did not track motion angle. This motivated the development-only comparison of anatomically pooled summaries before the fresh final images were recorded.

## Reproduce

### Second-generation model (AxoSim medium)

The current results use the medium AxoSim model (GRU width 128, 1 ms steps, 1,278 event channels). Its package keeps the import name `axosim`, so it needs its own environment:

```bash
uv venv --python 3.12 .venv-medium
uv pip install --python .venv-medium/bin/python -r requirements-medium.lock
uv pip install --python .venv-medium/bin/python --no-deps -e . -e data/deps/flyvis-src
cp /path/to/medium/model.pt data/checkpoints/axosim-medium.pt   # SHA-256 0c359c29…87ad
```

`axosim` is pinned to commit `7a65caf` of the private `Axym-Labs/axosim` repository (`axosim-medium` extra in `pyproject.toml`). The graph is propagated every millisecond: each cell transmits `(V_mV + 67.7) / 10`, and the signed input of a target is read as the expected number of excitatory (positive part) or inhibitory (negative part) events per millisecond, spread uniformly over its 639 sites and fed through the model's summed-input path.

```bash
PY=.venv-medium/bin/python
$PY -m axosim_demo.vision_medium verify-summed-path --output data/vision_medium/summed-path-verification.json
$PY -m axosim_demo.vision_medium moving-edge --config configs/flyvis_moving_edge_medium.json --root data/flyvis --output data/vision_medium
$PY -m axosim_demo natural-geometry record --config configs/natural_geometry_medium.json --device cuda
$PY -m axosim_demo natural-geometry analyze --config configs/natural_geometry_medium.json --device cuda
$PY -m axosim_demo natural-geometry render-plots --config configs/natural_geometry_medium.json
$PY -m axosim_demo natural-manifold run --config configs/natural_film_v4_medium.json --root data/flyvis --output data/natural_manifold/result-v4-medium --device cuda
$PY -m axosim_demo limit-cycle run --config configs/limit_cycle_return_medium.json --root data/flyvis --output data/natural_manifold/limit-cycle-medium --device cuda
```

### First-generation model (AxoSim-Lite)

Use Python 3.12 on Linux:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-demo.lock
uv pip install --python .venv/bin/python --no-deps -e .
```

Prepare the trained checkpoint; there is no random-weight fallback:

```bash
.venv/bin/python scripts/prepare_axosim_demo.py \
  --checkpoint-source /path/to/axosim-lite-t24-s8.pt
```

Then run the complete protocol:

```bash
PYTHONPATH=src .venv/bin/python -m axosim_demo natural-geometry prepare
PYTHONPATH=src .venv/bin/python -m axosim_demo natural-geometry record --device cuda
PYTHONPATH=src .venv/bin/python -m axosim_demo natural-geometry analyze --device cuda
PYTHONPATH=src .venv/bin/python -m axosim_demo natural-geometry render-plots
```

The neural-state film has a separate stimulus and score contract. Place the three pinned Pexels source clips at `data/natural_manifold/sources/{woodland,ocean,city}.mp4`; the builder verifies their hashes and downloads the public-domain apple, eight distinct landscape photographs and selected public-domain Voyager Golden Record files when needed:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_neural_film_sources.py

PYTHONPATH=src .venv/bin/python -m axosim_demo natural-manifold run \
  --config configs/natural_manifold_spatial.json \
  --root data/flyvis --output data/natural_manifold/result-2min --device cuda

PYTHONPATH=src .venv/bin/python -m axosim_demo natural-manifold render \
  --config configs/natural_manifold_spatial.json \
  --recording data/natural_manifold/result-2min/manifold-recording.npz \
  --summary data/natural_manifold/result-2min/summary.json \
  --output data/natural_manifold/rendered-2min
```

Run and render the full-state perturbation test:

```bash
PYTHONPATH=src .venv/bin/python -m axosim_demo limit-cycle run \
  --config configs/limit_cycle_return.json \
  --root data/flyvis \
  --output data/natural_manifold/limit-cycle \
  --device cuda

PYTHONPATH=src .venv/bin/python -m axosim_demo limit-cycle render \
  --summary data/natural_manifold/limit-cycle/limit-cycle-summary.json \
  --distances data/natural_manifold/limit-cycle/limit-cycle-distances.npz \
  --output data/natural_manifold/limit-cycle/figures
```

The experiment contract is [`configs/natural_geometry_medium.json`](configs/natural_geometry_medium.json) (first generation: [`configs/natural_geometry.json`](configs/natural_geometry.json)). The medium configs pin the AxoSim checkpoint SHA-256 (`0c359c29ef03387c034e5ec8aaea4b1585df854aa6a9524ed724d070759e87ad`; first generation `19a045bf5b62ca92ab547934ca031e31f464ff2421f0d07b60d8278189889626`), the expanded graph hash, sampling seed, split, stimulus, fitting procedure, and display settings. Image manifests preserve source IDs, hashes, URLs, licenses and attributions.

## Supporting scientific work

- The same substituted circuit reached mean held-out T4/T5 moving-edge peak-tuning correlation 0.358 versus 0.279 after a within-type retinotopy scramble. T4c preferred-direction error was 0.75°, while its direction-selectivity magnitude remained weak at 0.0019 versus the 0.627 FlyVis reference. The calibration grid (12 trained cells × 7 gains) selected the Allen cell `specimen_473601979` at 4 expected events per unit of weighted input.
- Exact whole-connectome routing advances 127,400 AxoSim states while retaining 14,687,178 pair edges and 52,793,639 anatomical contacts at about 0.70 GiB peak CUDA allocation. Its first uniform dendritic-route hypothesis did not reproduce published grooming specificity.
- A dopamine-gated mushroom-body experiment retained all 162,517 released neurons and adapted only anatomical KC→MBON edges. Its preregistered reversal gate failed, so it remains a negative result rather than a demo.

The checkpoint's mammalian training domain limits biological interpretation, but it does not block the experiment. A body video remains out of scope until a validated neural-to-muscle chain generates movement without an inserted controller.

See [upstream attribution](UPSTREAM.md) and the private companion research record in `axosim-demo-internal`.
