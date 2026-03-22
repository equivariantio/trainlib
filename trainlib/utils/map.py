from collections import defaultdict


def nested_defaultdict(
    depth: int,
    final: type = dict,
) -> defaultdict:
    if depth == 1:
        return defaultdict(final)
    return defaultdict(lambda: nested_defaultdict(depth - 1, final))
