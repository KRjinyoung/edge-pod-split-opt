"""Costs of the BigComp 2026 paper: J1 (eq. 1), J2 (eq. 2), capacity constraints (eqs. 4, 5)."""


def j1(nb, cb, nt, ct, alpha_b, alpha_t):
    return alpha_b * cb * nb + alpha_t * ct * nt


def j2(pb, pt, nb, nt, prev, a):
    """Pod cold-start cost. prev = (PB, PT, NB, NT) of the previous epoch, or None (no pods yet:
    every pod is new, which equals case (i) of eq. 2)."""
    if prev is None:
        return a * (nb + nt)
    ppb, ppt, pnb, pnt = prev
    if pt != ppt:
        return a * (nb + nt)
    if pb != ppb:
        return a * (nb + max(nt - pnt, 0))
    return a * (max(nb - pnb, 0) + max(nt - pnt, 0))


def capacity_ok(nb, cb, nt, ct, theta_e, theta_r, cap_e, cap_r):
    return nb * cb + theta_e <= cap_e and nt * ct + theta_r <= cap_r
