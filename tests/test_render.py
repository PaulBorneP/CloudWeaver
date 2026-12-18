"""cloudweaver.render: the p-KID tile cut (RTTOV itself is not a dependency; the grouped KID is
tested in test_score.py)."""
import numpy as np
import pytest

pytest.importorskip("pyproj")
from cloudweaver.render import pkid  # noqa: E402


def test_to_uint8_tiles():
    bt = np.linspace(200, 260, 256 * 256).reshape(256, 256)
    x = pkid.to_uint8(bt, 8)
    assert x.shape == (64, 3, 32, 32) and x.dtype == np.uint8
    assert x[0, 0, 0, 0] == 255 and x[-1, 0, -1, -1] == 0     # cold = white, warm = black
    np.testing.assert_array_equal(x[:, 0], x[:, 2])


def test_score_pkid_is_the_pkid_command(capsys):
    from cloudweaver.eval import main
    with pytest.raises(SystemExit) as e:
        main(["score", "pkid", "--help"])
    assert e.value.code == 0
    assert "usage: cloudweaver score pkid" in capsys.readouterr().out
