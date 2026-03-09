"""Inspection decision logic — tolerance checking and spring-type inference."""

DECISIONS = (
    "PASS",
    "FAIL_OD_LOW",
    "FAIL_OD_HIGH",
    "FAIL_HEIGHT_LOW",
    "FAIL_HEIGHT_HIGH",
    "UNKNOWN_OBJECT",
    "FOREIGN_OBJECT",
    "OVERLAP_OR_JAM",
    "NEED_CALIBRATION",
)


def inspect_spring(od_mm, height_mm, tolerances):
    """Compare measured OD and height against one spring type's tolerances.

    Args:
        od_mm: Measured outer diameter in mm.
        height_mm: Measured height in mm.
        tolerances: Dict with 'od_range' [min, max] and 'height_range' [min, max].

    Returns:
        One of the DECISIONS strings.
    """
    od_min, od_max = tolerances["od_range"]
    ht_min, ht_max = tolerances["height_range"]

    if od_mm < od_min:
        return "FAIL_OD_LOW"
    if od_mm > od_max:
        return "FAIL_OD_HIGH"
    if height_mm < ht_min:
        return "FAIL_HEIGHT_LOW"
    if height_mm > ht_max:
        return "FAIL_HEIGHT_HIGH"

    return "PASS"


def infer_spring_type(dim1_mm, dim2_mm, spring_config):
    """Infer which spring type matches the two measured dimensions.

    Tries both dimension assignments (dim1→OD / dim2→height and the
    reverse) because camera orientation determines which physical axis
    maps to the shorter/longer measured dimension.

    Note: spring_1 and spring_4 have identical tolerance ranges and
    cannot be distinguished by measurement alone.

    Returns:
        (spring_type, decision, swapped) tuple.
        *swapped* is True when the reversed assignment matched.
        Returns ("unknown", "UNKNOWN_OBJECT", False) if no type matches.
    """
    matches = []

    for name, tol in spring_config.items():
        od_min, od_max = tol["od_range"]
        ht_min, ht_max = tol["height_range"]

        # Assignment A: dim1 → OD, dim2 → height
        if od_min <= dim1_mm <= od_max and ht_min <= dim2_mm <= ht_max:
            matches.append((name, "PASS", False))

        # Assignment B: dim1 → height, dim2 → OD
        if od_min <= dim2_mm <= od_max and ht_min <= dim1_mm <= ht_max:
            matches.append((name, "PASS", True))

    if len(matches) >= 1:
        return matches[0]

    return ("unknown", "UNKNOWN_OBJECT", False)
