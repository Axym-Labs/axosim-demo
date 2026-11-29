"""Second-generation adapter: the summed-input path reproduces the event path."""
from pathlib import Path

import pytest

pytest.importorskip("axosim.neuron.step")

from axosim_demo.vision_medium import DEFAULT_CHECKPOINT, load_medium, verify_summed_path  # noqa: E402

pytestmark = pytest.mark.skipif(not Path(DEFAULT_CHECKPOINT).exists(), reason="medium checkpoint not present")


@pytest.mark.parametrize("cell", ["neuronio_hay_cell1", "specimen_478586295"])
def test_integer_events_through_summed_path_match_stepper(cell):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, saved = load_medium()
    result = verify_summed_path(model, saved["cell_index"][cell], rows=8, steps=60, device=device)
    if device == "cuda":  # the device of the recorded runs: identical arithmetic
        assert result["stepper_vs_summed_bitwise_equal"]
    else:  # CPU kernels may round the broadcast cell map differently in the last bit
        assert result["stepper_vs_summed_max_abs_mv"] < 1e-4
    assert result["stepper_vs_fast_gru_cell_max_abs_mv"] < 0.05
