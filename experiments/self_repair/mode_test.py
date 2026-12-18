"""Relation discovery by exact-match mode. Given the model's answers y = f(a, b) and t = f(edit(a, b)) on many
problems, finds the small-integer relation t = al*y + be*a + ga*b + de that holds on the most problems, and calibrates
it against the second-best relation (the null). No majority over answers is needed.
mode_fit(y, a, b, t) -> best (al, be, ga, de) and its exact-match rate."""
import numpy as np

AL = (-1, 0, 1, 2)
R10 = np.arange(-10, 11)


def match_table(y, a, b, t):
    """rates[(al, be, ga, de)] for every grid tuple, as a dense array [al, be, ga, de]."""
    y, a, b, t = (np.asarray(v, dtype=np.int64) for v in (y, a, b, t))
    n = len(t)
    out = np.zeros((len(AL), 21, 21, 21))
    for i, al in enumerate(AL):
        for j, be in enumerate(R10):
            base = t - al * y - be * a
            for k, ga in enumerate(R10):
                r = base - ga * b + 10
                ok = (r >= 0) & (r <= 20)
                out[i, j, k] = np.bincount(r[ok], minlength=21)[:21] / n
    return out


def idx_to_tuple(ix):
    i, j, k, l = ix
    return (AL[i], int(R10[j]), int(R10[k]), int(R10[l]))


def mode_accept(A, B, min_rate=0.15, margin=3.0):
    """A, B: (y, a, b, t) of the two halves. Best tuple chosen on A; accepted if on B its rate >= min_rate and
    >= margin x the best OTHER tuple's rate on B."""
    tA, tB = match_table(*A), match_table(*B)
    ix = np.unravel_index(np.argmax(tA), tA.shape)
    rB = tB[ix]
    tB2 = tB.copy()
    tB2[ix] = -1
    other = tB2.max()
    return idx_to_tuple(ix), float(tA[ix]), float(rB), float(other), bool(rB >= min_rate and rB >= margin * other)
