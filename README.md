# AxoSim natural-vision geometry

This fork of [NeuroMechFly / FlyGym](https://github.com/NeLy-EPFL/flygym) runs a frozen pretrained AxoSim neuron model on the exact expanded FlyVis visual-circuit graph. The current demonstration measures neural responses directly; it contains no gait controller, steering rule, replay, behavior state machine, motor decoder, or simulated behavioral claim.

The two-minute film and interpretability results are published in [Finding Visual Dynamics in a Simulated Fly Brain](https://axym.org/work/axosim-fly-geometry/).

## Current result

The current display cohort contains **1,000 natural photographs**—500 from ImageNet-1k and 500 licensed research-grade iNaturalist observations spanning 494 species. Each moves in 12 known directions across the 721-column fly retinal lattice, producing 12,000 trials. Every trial runs the full 45,669-cell / 1,513,231-edge graph and records all 5,768 T4a–d and T5a–d neurons. Every neuron is the small AxoSim model (second generation, the population model), stepped every millisecond; it outputs soma membrane voltage in millivolts. The graded input of each cell is read as the expected number of excitatory or inhibitory synaptic events per millisecond on the model's 639 dendritic sites.

The scientific score remains isolated to the original frozen 60-photograph cohort: 48 development photographs and 12 final photographs. The other 940 photographs affect the unsupervised display geometry only. The scored analysis removes each photograph's angle-averaged response. A development-only, six-fold grouped comparison of readouts (`motion_readouts.py select`: which cell types, voltage or hidden state or spike probability, time window, latency and phase summaries, per-cell normalization) selected the time course of the cell-normalized voltage of T4a–d, T5a–d and their eight columnar input types: every cell's voltage is scaled by its spread over the 12 directions of its photograph, then summarized by the mean and standard deviation within each type in six 40 ms bins after motion onset. Twelve additional photographs were then opened as a final test set:

- 12-way held-out balanced accuracy: **0.5347** (chance **0.0833**; image-bootstrap 95% interval **[0.4304, 0.6458]**)
- circular mean absolute error: **49.4°** (image-bootstrap 95% interval **[37.1°, 61.5°]**)
- within-image label-permutation test: **p = 0.00050**
- learned 10D distance correlation on held-out-image pairs: **r = 0.310** (development pairs 0.831; the subspace keeps 1.0% of the readout's variance)
- first circular harmonic: **47.4%** of direction-modulated power

The accuracy is one-of-12 optic-flow direction decoding on 144 trials from photographs absent from representation selection and decoder training. The distance correlation compares pairwise distance in the learned neural space with true circular motion-angle separation on those held-out photographs. It asks whether nearby directions have nearby neural states. Neither score measures image classification, taxonomy, behavior, or calibrated fly electrophysiology.

The claim gate passed. These numbers establish generalization of a direction signal to unseen natural photographs in this frozen substituted circuit. The last-window T4/T5 readout of the first protocol reaches only 0.2083 here. They do not establish calibrated fly electrophysiology, object recognition, behavior, or a learned phylogeny.

## Figure and video suite

The static suite reconstructs the individual figure compositions from Goodfire's [Finding the Tree of Life in Evo 2](https://www.goodfire.com/research/phylogeny-manifold) at their original pixel dimensions: the radial tree, sampling schematic, three-card UMAP, nearest-neighbor construction, two-panel distance card, three-panel held-out subspace card, residual card, statistic card, and raw/learned 3D views. The implementation uses Tectonic, TikZ and PGFPlots with Inter; it does not use Matplotlib. Every figure is retained as an editable `.tex` source, vector PDF and raster preview.

All 12,000 voltage samples fit the raw display embeddings; the learned-subspace displays show the 720 scored trials. A six-setting sweep selected the raw-activation UMAP at 90 neighbors / 0.40 minimum distance for trustworthiness and canvas coverage. A follow-up sweep selected the learned motion-space UMAP at 60 neighbors / 0.02 minimum distance with spectral initialization for coherent circular topology while retaining high local trustworthiness. The TikZ figures retain enough deterministically sampled points to show the density of both manifolds. The raw view places the twelve directions of each photograph on nearly one point; the learned view of the selected readout forms a cyclic motion manifold. The semantic substitutions are image labels for biological clades, optic-flow angle for phylogenetic distance, whole-image holdouts for clade holdouts, and AxoSim soma voltage for hidden activation. The tree documents ImageNet WordNet and iNaturalist taxonomic labels only; no neural fit or score uses it.

The retinotopic voltage fields and circular-harmonic figure adapt the natural-image and curve-response ideas in Goodfire's [Uncovering Neural Geometry in Vision Models](https://www.goodfire.com/research/bsf-vision). All plotted neural values derive from persisted AxoSim voltages. Goodfire's rotating 3D GIFs are represented as fixed-camera vector frames because presentation rotation was explicitly rejected.

The neural-state film shows one continuous 136-second AxoSim run: three 40-second licensed clips (a first-person drone flight along a forest road, a walk down a graffiti-covered lane and koi just beneath the water surface) followed by three public-domain ISS photographs, each held for five seconds. Every displayed frame is the AxoSim input at that time. The film records 2,884 L1, Mi1, T4c and T5c cells and places their states, one every 16 ms, into the slowly rotating 3D state space of the interactive connectome demo, among the reference states of its database images and preset clips (`natural-manifold place`).

A held-out temporal-block classifier separates the 27 five-second windows at **0.676** balanced accuracy versus **0.034** for the time-matched continuous mean-gray control (chance **0.037**); most errors confuse windows of the same clip. Across the three transitions into the held photographs, the median distance to the photograph's late recurrent orbit decreases by a factor of **4.14**. Under each held photograph the dominant frequency is the same in consecutive 1.5-second windows (**28.00**, **29.33** and **27.33 Hz**, drift **0 Hz**), and oscillation-amplitude ratios range from **0.991 to 1.071**. Among the film's four recorded types the oscillation is carried by T4c: 671 of the 721 T4c cells fluctuate by more than 1 mV throughout the hold, while L1, Mi1 and T5c cells stay nearly constant. Holding each of the 60 scored photographs still (`motion_readouts.py held`) shows the rhythm in the ON motion pathway: the mean voltage of T4a, Tm3 and T4c oscillates with a standard deviation of 1.2–1.4 mV, near 28 Hz in T4a and T4c and near 20 Hz in Tm3, T4b and T4d, while lamina cells and the OFF inputs Tm1, Tm2 and Tm9 stay below 0.05 mV.

The perturbation-and-return experiment tests whether this orbit attracts nearby states within the substituted model. It displaces all **3,870,397 free recurrent-state variables**—32 GRU state values, 64 synaptic filter traces and one propagated activity value for each of 39,901 unclamped recurrent cells—and measures phase-insensitive distance to the pre-perturbation orbit against a matched unperturbed continuation. Across six constant images, the **0.10σ** displacement returns in **30/30** trials and the **0.25σ** displacement returns in **30/30** trials. Both preregistered gates pass, establishing evidence for input-dependent limit cycles in the full recurrent state.

The first full-spatial representation is preserved as a negative development result. Its final-image classifier scored 0.0417 balanced accuracy and its raw nearest-neighbor geometry did not track motion angle. This motivated the development-only comparison of anatomically pooled summaries before the fresh final images were recorded.

## Reproduce

### Second-generation model (AxoSim small)

The current results use the small AxoSim model (GRU width 32, rank-16 site rows, four banks of 16 synaptic filters, 1 ms steps, 1,278 event channels); the same configs with `_medium` run the medium model. Its package keeps the import name `axosim`, so it needs its own environment:

```bash
uv venv --python 3.12 .venv-medium
uv pip install --python .venv-medium/bin/python -r requirements-medium.lock
uv pip install --python .venv-medium/bin/python --no-deps -e . -e data/deps/flyvis-src
cp /path/to/small/model.pt data/checkpoints/axosim-small.pt     # SHA-256 563cbad0…c36a
```

`axosim` is pinned to the PyPI release 0.2.0 (`axosim-medium` extra in `pyproject.toml`, which serves both second-generation models; it needs its own environment, because the first-generation package has the same import name). The graph is propagated every millisecond: each cell transmits `(V_mV + 67.7) / 10`, and the signed input of a target is read as the expected number of excitatory (positive part) or inhibitory (negative part) events per millisecond, spread uniformly over its 639 sites and fed through the model's summed-input path.

```bash
PY=.venv-medium/bin/python
$PY -m axosim_demo.vision_medium verify-summed-path --checkpoint data/checkpoints/axosim-small.pt --output data/vision_small/summed-path-verification.json
$PY -m axosim_demo.vision_medium moving-edge --config configs/flyvis_moving_edge_small.json --root data/flyvis --output data/vision_small --checkpoint data/checkpoints/axosim-small.pt
$PY -m axosim_demo natural-geometry record --config configs/natural_geometry_small.json --device cuda
$PY -m axosim_demo natural-geometry analyze --config configs/natural_geometry_small.json --device cuda
$PY -m axosim_demo natural-geometry render-plots --config configs/natural_geometry_small.json
$PY -m axosim_demo natural-manifold run --config configs/natural_film_v4_small.json --root data/flyvis --output data/natural_manifold/result-v4-small --device cuda
$PY -m axosim_demo limit-cycle run --config configs/limit_cycle_return_small.json --root data/flyvis --output data/natural_manifold/limit-cycle-small --device cuda
$PY scripts/held_still_settling.py --config configs/natural_film_v4_small.json --result data/natural_manifold/result-v4-small --output data/natural_manifold/result-v4-small/held-still-settling.json
$PY -m axosim_demo.motion_readouts record --device cuda                      # 60 scored photographs, 20 cell types, every 4 ms
$PY -m axosim_demo.motion_readouts edge-cells --device cuda                  # per-cell moving-edge selectivity of T4/T5
$PY -m axosim_demo.motion_readouts select --edge data/motion_readouts_small  # development photographs only
$PY -m axosim_demo.motion_readouts analyze --edge data/motion_readouts_small --name 'volt_cellnorm|t4t5_upstream|timecourse' --device cpu
$PY -m axosim_demo.motion_readouts held --device cuda && $PY -m axosim_demo.motion_readouts held-summary
```

The [interactive connectome demo](https://axym.org/work/axosim-connectome-demo/) runs the same small-model circuit in the browser (WebGPU). Because every cell is the same trained cell driven by two scalars per millisecond, its site rows, cell embedding and layer-norm affine maps fold into a few fixed matrices (`browser_small.fold_small`); a fused CUDA kernel (`small_kernel`, built with `torch.utils.cpp_extension`, which needs `nvcc` and `ninja`) runs the database with the same arithmetic as the browser's WGSL kernel. Contract: [`configs/browser_demo_small.json`](configs/browser_demo_small.json).

```bash
$PY -m axosim_demo.browser_small verify --output data/demo-work-small/verify-folding.json
$PY -m axosim_demo.browser_small export --output data/demo-work-small/site
$PY -m axosim_demo.demo_small fit-latent --db data/demo-image-db --work data/demo-work-small --manifest data/demo-work/manifest-20k.jsonl
$PY -m axosim_demo.demo_small run-videos --work data/demo-work-small
$PY -m axosim_demo.demo_small run-db --db data/demo-image-db --work data/demo-work-small --manifest data/demo-work/manifest-20k.jsonl \
  --first-ids data/demo-image-db/fallback/ids.json --perturbed-images 1000
$PY -m axosim_demo.demo_small finalize --work data/demo-work-small --db data/demo-image-db --site data/demo-work-small/site \
  --hub data/demo-work-small/hub --fallback-ids data/demo-image-db/fallback/ids.json
$PY -m axosim_demo.demo_small test-vectors --output data/demo-work-small/test-vectors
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

The experiment contract is [`configs/natural_geometry_small.json`](configs/natural_geometry_small.json). It pins the AxoSim checkpoint SHA-256 (`563cbad03787b198040031c56ff1b9c05b4d176fd0013d372969615cfc67c36a`), the expanded graph hash, sampling seed, split, stimulus, fitting procedure, and display settings. Image manifests preserve source IDs, hashes, URLs, licenses and attributions.

## Supporting scientific work

- The same substituted circuit reached mean held-out T4/T5 moving-edge peak-tuning correlation 0.417 versus 0.160 after a within-type retinotopy scramble. T4c preferred-direction error was 2.07°, while its direction-selectivity magnitude remained weak at 0.028 versus the 0.627 FlyVis reference. The calibration grid of the first protocol (every trained cell of the model × 7 input gains) selected the Allen cell `specimen_484559000` at 4 expected events per unit of weighted input.
- With the first-generation AxoSim-Lite model, exact whole-connectome routing advances 127,400 AxoSim states while retaining 14,687,178 pair edges and 52,793,639 anatomical contacts at about 0.70 GiB peak CUDA allocation. Its first uniform dendritic-route hypothesis did not reproduce published grooming specificity.
- A dopamine-gated mushroom-body experiment retained all 162,517 released neurons and adapted only anatomical KC→MBON edges. Its preregistered reversal gate failed, so it remains a negative result rather than a demo.

The checkpoint's mammalian training domain limits biological interpretation, but it does not block the experiment. A body video remains out of scope until a validated neural-to-muscle chain generates movement without an inserted controller.

See [upstream attribution](UPSTREAM.md) and the private companion research record in `axosim-demo-internal`.
