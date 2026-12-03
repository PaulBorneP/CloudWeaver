"""Write `tests/fixtures/fm_reference.pt`: for each case in `conftest.CASES`, the tiny
reference model's state_dict, its batch and its outputs (`conftest.reference_outputs`).

Written by the research code this repository was cut from. Regenerate only for a change that is *meant* to move the numbers, and say so in the
commit:

    python tests/make_fm_reference.py
"""
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]
from conftest import CASES, reference_batch, reference_module, reference_outputs  # noqa: E402

OUT = Path(__file__).parent / "fixtures" / "fm_reference.pt"


def main():
    ref = {}
    for case in CASES:
        m = reference_module(case)
        batch = reference_batch(case)
        ref[case] = {"state_dict": m.state_dict(), "batch": batch,
                     "outputs": reference_outputs(m, batch)}
    OUT.parent.mkdir(exist_ok=True)
    torch.save(ref, OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
