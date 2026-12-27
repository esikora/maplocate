"""ECC refinement (matchers/ecc.py): warp conventions, recovery of a small pose offset, exact score, guards."""

import cv2
import numpy as np
import pytest

from maplocate.matchers.ecc import ecc_refine, pose_from_warp, similarity_warp, warp_center, warp_ncc


def _scene(seed=0, n=240):
    img = np.random.default_rng(seed).random((n, n)).astype(np.float32)
    return cv2.GaussianBlur(img, (0, 0), 3)


def _template(rep, angle, rel, center, size=(100, 80)):
    w = similarity_warp(angle, rel, center, size)
    return cv2.warpAffine(rep, w, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), w


def test_similarity_warp_round_trips_through_pose_and_center():
    w = similarity_warp(33.0, 1.2, (50.0, 60.0), (40, 30))
    angle, rel, shear = pose_from_warp(w)
    assert angle == pytest.approx(33.0) and rel == pytest.approx(1.2) and shear == pytest.approx(0, abs=1e-9)
    assert warp_center(w, (40, 30)) == pytest.approx((50.0, 60.0))


def test_angle_matches_the_matchers_rotation():
    """The template is the map rotated CCW by the angle (as RotScaleTemplateMatcher rotates the mosaic)."""
    rep = _scene()
    tmpl, _ = _template(rep, 20.0, 1.0, (120.0, 120.0))
    m = cv2.getRotationMatrix2D((120.0, 120.0), 20.0, 1.0)
    rot = cv2.warpAffine(rep, m, rep.shape[::-1])
    assert warp_ncc(tmpl, rot, np.ones_like(rep), similarity_warp(0.0, 1.0, (120.0, 120.0), (100, 80)), 0.9) > 0.99


def test_ecc_recovers_a_small_offset_and_scores_exactly():
    rep = _scene()
    valid = np.ones_like(rep)
    tmpl, truth = _template(rep, 3.0, 1.04, (118.3, 121.7))
    w0 = similarity_warp(0.0, 1.0, (120.0, 120.0), (100, 80))
    assert warp_ncc(tmpl, rep, valid, w0, 0.9) < 0.9
    w = ecc_refine(tmpl, rep, valid, w0)
    assert w is not None
    angle, rel, shear = pose_from_warp(w)
    assert angle == pytest.approx(3.0, abs=0.1) and rel == pytest.approx(1.04, abs=0.003) and shear < 0.01
    assert warp_center(w, (100, 80)) == pytest.approx((118.3, 121.7), abs=0.2)
    assert warp_ncc(tmpl, rep, valid, w, 0.9) > 0.99


def test_invalid_or_flat_placements_score_minus_one():
    rep = _scene()
    tmpl, w = _template(rep, 0.0, 1.0, (120.0, 120.0))
    valid = np.ones_like(rep)
    valid[:, :150] = 0
    assert warp_ncc(tmpl, rep, valid, w, 0.9) == -1.0
    assert warp_ncc(tmpl, np.full_like(rep, 0.5), np.ones_like(rep), w, 0.9) == -1.0


def test_ecc_gives_up_far_from_the_basin():
    rep = _scene()
    tmpl, _ = _template(rep, 0.0, 1.0, (120.0, 120.0))
    w = ecc_refine(tmpl, np.zeros_like(rep), np.ones_like(rep), similarity_warp(0.0, 1.0, (120.0, 120.0), (100, 80)))
    assert w is None
