"""Tests for core.inspector — run with: python -m pytest tests/"""

from core.inspector import inspect_spring, infer_spring_type


SPRING_1_TOL = {"od_range": [24.60, 25.00], "height_range": [10.25, 10.75]}


def test_pass():
    assert inspect_spring(24.80, 10.50, SPRING_1_TOL) == "PASS"


def test_fail_od_low():
    assert inspect_spring(24.00, 10.50, SPRING_1_TOL) == "FAIL_OD_LOW"


def test_fail_od_high():
    assert inspect_spring(26.00, 10.50, SPRING_1_TOL) == "FAIL_OD_HIGH"


def test_fail_height_low():
    assert inspect_spring(24.80, 9.00, SPRING_1_TOL) == "FAIL_HEIGHT_LOW"


def test_fail_height_high():
    assert inspect_spring(24.80, 12.00, SPRING_1_TOL) == "FAIL_HEIGHT_HIGH"


def test_boundary_pass():
    """Boundary values should be inclusive (PASS)."""
    assert inspect_spring(24.60, 10.25, SPRING_1_TOL) == "PASS"
    assert inspect_spring(25.00, 10.75, SPRING_1_TOL) == "PASS"


def test_infer_spring_6():
    """Spring 6 (OD ~11mm, height ~60mm) should be unambiguous."""
    config = {
        "spring_6": {"od_range": [11.00, 11.40], "height_range": [59.40, 60.00]},
        "spring_1": {"od_range": [24.60, 25.00], "height_range": [10.25, 10.75]},
    }
    stype, decision, _ = infer_spring_type(11.20, 59.70, config)
    assert stype == "spring_6"
    assert decision == "PASS"


def test_infer_swapped_dimensions():
    """Dimensions presented in opposite order should still match."""
    config = {
        "spring_6": {"od_range": [11.00, 11.40], "height_range": [59.40, 60.00]},
    }
    stype, decision, swapped = infer_spring_type(59.70, 11.20, config)
    assert stype == "spring_6"
    assert swapped is True


def test_infer_unknown():
    """Measurements that match no type should return UNKNOWN_OBJECT."""
    config = {
        "spring_1": {"od_range": [24.60, 25.00], "height_range": [10.25, 10.75]},
    }
    stype, decision, _ = infer_spring_type(50.0, 50.0, config)
    assert stype == "unknown"
    assert decision == "UNKNOWN_OBJECT"
