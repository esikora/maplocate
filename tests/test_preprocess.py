"""Representations (preprocess.py): the ridge channel finds line centres and suppresses step edges."""

import numpy as np
import pytest

from maplocate.preprocess import get_representation, ridge_strength


def _scene():
    img = np.full((80, 120), 120, np.uint8)
    img[:, 60:] = 170  # a step edge at x = 60
    img[20, :] = 80  # a dark 1-px line (a path); in the right half on bright ground
    img[:, 30] = 190  # a bright 1-px line
    return img


def test_ridges_mark_lines_of_both_polarities_but_not_steps():
    r = ridge_strength(_scene())
    assert r[50, 30] > 6 and r[20, 90] > 6  # bright and dark line centres
    assert r[50, 55:66].max() < 6  # the step edge, away from the lines
    assert r[50, 70:110].max() < 1  # flat area


def test_ridge_representations_and_their_levels():
    img = _scene()
    for name in ("ridges", "edges+ridges"):
        rep = get_representation(name)(img)
        assert rep.dtype == np.float32 and rep.shape == img.shape and rep.max() > 0
        assert get_representation(name, 1.6)(img).sum() >= rep.sum()  # a level only lowers the thresholds
    with pytest.raises(ValueError, match="edge or ridge"):
        get_representation("gray", 1.6)
