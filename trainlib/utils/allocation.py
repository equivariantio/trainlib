"""Deterministic integer allocation of fractional counts."""

import math
from collections.abc import Sequence


def allocate_counts(
    count: int, fractions: Sequence[float], *, require_each: bool = False
) -> list[int]:
    """Compute largest-remainder allocation.

    Given a number of items (``count``) to split up fractionally according to
    ``fractions``, produce a list of integer splits as close to the fractional
    splits as possible. If the direct split sizes produced from rounding down
    leave a remainder, assign any such leftovers in the order of
    largest-to-smallest splits (guaranteeing the allocation meets ``count``).

    If ``require_each`` is set, an error is thrown if a split corresponding to
    a non-zero fraction is ultimately assigned no count value. This can happen
    pretty easily for small counts or small fractions. For instance:

    .. code-block:: text

        # given
        -> count=3
        -> fractions=[0.5, 0.25, 0.25]

        # initially assigned:
        -> targets=[1.5, 0.75, 0.75]
        -> counts=[1, 0, 0]

        # diffs used to determine order
        -> [0.5, 0.75, 0.75]

        # during remainder allocation:
        -> counts=[1, 1, 1]

    Here the differences in the smaller quarter-split fractions outweighs the
    remaining difference wanted for the larger half-split fraction, so they
    receive priority allocation for the remainder, and all splits get
    something. But the large split could outweigh smaller splits when it's even
    more extreme, receiving priority for the remainder value and leaving a
    small split behind:

    .. code-block:: text

        # given
        -> count=3
        -> fractions=[0.6, 0.2, 0.2]

        # initially assigned:
        -> targets=[1.8, 0.6, 0.6]
        -> counts=[1, 0, 0]

        # diffs used to determine order
        -> [0.8, 0.6, 0.6]

        # during remainder allocation:
        -> counts=[2, 1, 0]

    Here there's no natural way to appropriately assign the count value over
    splits if we prioritize distributing remainders to those splits with the
    largest residuals. In this second case, a value error would be raised if
    ``require_each`` was set.
    """
    fractions = list(fractions)
    if type(count) is not int or count < 0 or not fractions:
        raise ValueError("Provide a nonnegative count and nonempty fractions")

    bad_frac = [not math.isfinite(f) or f < 0 for f in fractions]
    frac_whole = math.isclose(sum(fractions), 1)
    if any(bad_frac) or not frac_whole:
        raise ValueError(
            "Fractions must be finite, nonnegative, and sum to one"
        )

    targets = [count * f / sum(fractions) for f in fractions]
    counts = [math.floor(t) for t in targets]
    order = sorted(
        range(len(counts)), key=lambda i: (-(targets[i] - counts[i]), i)
    )
    for i in order[: (count - sum(counts))]:
        counts[i] += 1

    if require_each and any(
        f > 0 and n == 0 for f, n in zip(fractions, counts, strict=True)
    ):
        raise ValueError(
            f"Allocation of {count} items at fractions {fractions} leaves an "
            "empty split/stratum for a bucket with a positive-fraction; "
            "increase the count or revise the fractions."
        )

    return counts
