"""The refactor's numerical safety net: the tiny root-method FM model, rebuilt from the
current code with the weights saved in `tests/fixtures/fm_reference.pt`, must reproduce the
saved conditioning, denoiser output, seeded losses and generations
(`conftest.reference_outputs`). Stripping flags or moving the diffusers patching into the
denoiser must not change a number; `make_fm_reference.py` says when regenerating is legit."""
from pathlib import Path

import pytest
import torch

from conftest import CASES, reference_module, reference_outputs

FIXTURE = Path(__file__).parent / "fixtures" / "fm_reference.pt"


@pytest.fixture(scope="module")
def reference():
    return torch.load(FIXTURE, weights_only=False)


@pytest.mark.parametrize("case", CASES)
def test_reproduces_reference(reference, case):
    ref = reference[case]
    m = reference_module(case, seed=1)          # another init: the weights must come from the file
    m.load_state_dict(ref["state_dict"], strict=True)
    got = reference_outputs(m, ref["batch"])
    assert got.keys() == ref["outputs"].keys()
    for k, want in ref["outputs"].items():
        torch.testing.assert_close(got[k], want, atol=1e-5, rtol=1e-5, msg=lambda s: f"{k}: {s}")
