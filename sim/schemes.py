"""Comparison schemes as candidate filters on (PB, PT, NB, CB, NT, CT). Same objective and fallback for all."""


def proposed(c):
    return True


def fo(c):
    """Fully offloading: no computation on the device (paper's PB = 1 is our PB = 0)."""
    return c[0] == 0


def ssp(c):
    """Single split point, one pod in total: either body only (PT = 45) or tail only (PT = PB).
    Valid candidates have N >= 1 for every non-empty stage, so NB + NT = 1 implies exactly that."""
    return c[2] + c[4] == 1


def tsp(c):
    """Two split points, at most one pod per cloud."""
    return c[2] <= 1 and c[4] <= 1


SCHEMES = {"proposed": proposed, "fo": fo, "ssp": ssp, "tsp": tsp}
