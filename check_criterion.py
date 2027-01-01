"""Checks of the identities, examples and figure formulas of the paper.

Standard library only.  Run:  python3 check_criterion.py
All tests use exact rational arithmetic except the sine vectors of Theorem 4.1
and the square roots in the figure formulas.
"""
import math
import random
from collections import defaultdict
from fractions import Fraction as Fr
from itertools import product


def spectral(levels, probs):
    """Atoms of the spectral measure of an i.i.d. generator (Lemma 3.1).

    X takes the value levels[i] with probability probs[i]; the law is rescaled
    to mean one, which does not change the points X/(X+Y).
    """
    assert sum(probs) == 1
    mean = sum(a * p for a, p in zip(levels, probs))
    atoms = defaultdict(Fr)
    for (a, p), (c, s) in product(zip(levels, probs), repeat=2):
        if a + c == 0:
            continue
        atoms[Fr(a) / (a + c)] += p * s * (a + c) / (2 * mean)
    return {q: m for q, m in atoms.items() if m}


def check_examples():
    f = Fr
    nu = spectral([f(1, 2), f(2)], [f(2, 3), f(1, 3)])
    assert nu == {f(1, 5): f(5, 18), f(1, 2): f(4, 9), f(4, 5): f(5, 18)}

    nu = spectral([1, 4, 16], [f(4, 7), f(2, 7), f(1, 7)])
    assert nu == {f(1, 2): f(12, 49), f(1, 5): f(10, 49), f(4, 5): f(10, 49),
                  f(1, 17): f(17, 98), f(16, 17): f(17, 98)}
    c4 = f(4, 5) * nu[f(1, 5)]
    c16 = f(8, 17) * nu[f(1, 17)]
    assert (c4, c16) == (f(8, 49), f(4, 49))
    assert phi(c4, c16) == nu[f(1, 2)] == f(12, 49) < 2 * (c4 + c16)

    # first rejected example: atoms 1/3 at 1/5, 1/2, 4/5
    c0, c4 = f(1, 3), f(4, 5) * f(1, 3)
    assert c4 == f(4, 15) <= c0 < 2 * c4 == f(8, 15)
    # second rejected example: 1/3 at 1/2, 1/6 at 1/10, 1/5, 4/5, 9/10
    c0, c4, c9 = f(1, 3), f(4, 5) * f(1, 6), f(3, 5) * f(1, 6)
    assert (c4, c9) == (f(2, 15), f(1, 10))
    assert 2 * c4 <= c0 and 2 * c9 <= c0 and 2 * (c4 + c9) - c0 == f(2, 15)


def check_construction(trials=2000, seed=1):
    """Sufficiency step of Theorem 1.1 on the levels 1, 4, 16, 64, 256."""
    rng = random.Random(seed)
    levels = [4 ** k for k in range(5)]
    roots = [2 ** k for k in range(5)]
    for _ in range(trials):
        v = [Fr(rng.choice([0, 0, 1, 2, 3, 5, 7]), rng.randint(1, 4))
             for _ in levels]
        if not any(v):
            continue
        sigma = sum(x / s for x, s in zip(v, roots))
        tau = sum(x * s for x, s in zip(v, roots))
        w = sigma * tau
        probs = [x / (sigma * s) for x, s in zip(v, roots)]
        nu = spectral(levels, probs)
        assert w * nu.get(Fr(1, 2), 0) == sum(x * x for x in v)
        for k in range(1, 5):
            rho, root = 4 ** k, 2 ** k
            edge = sum(v[i] * v[i + k] for i in range(5 - k))
            assert w * nu.get(Fr(1, 1 + rho), 0) == Fr(1 + rho, 2 * root) * edge
        assert sum(nu.values()) == 1


def phi(x, y):
    if x >= 4 * y:
        return 2 * x - 2 * y
    return 2 * y + x * x / (4 * y)


def check_resonant_pair():
    """The two factorisations in the proof of Theorem 4.4."""
    for i, j in product(range(0, 25), repeat=2):
        x, y = Fr(i, 24), Fr(j, 24)
        if x >= 4 * y:
            factors = [(y, (1, 2, 1)), ((x - 4 * y) / 2, (1, 1, 0)),
                       ((x - 4 * y) / 2, (0, 1, 1))]
        else:
            factors = [(y, (1, x / (2 * y), 1))]
        assert all(w >= 0 and min(u) >= 0 for w, u in factors)
        d = [[sum(w * u[a] * u[b] for w, u in factors) for b in range(3)]
             for a in range(3)]
        assert d[0][1] + d[1][2] == x and d[0][2] == y
        assert d[0][0] + d[1][1] + d[2][2] == phi(x, y)


HORN = [[1 if abs(i - j) in (0, 2, 3) else -1 for j in range(5)]
        for i in range(5)]


def pivots(matrix):
    a = [row[:] for row in matrix]
    out = []
    for k in range(len(a)):
        out.append(a[k][k])
        assert a[k][k] > 0
        for i in range(k + 1, len(a)):
            factor = a[i][k] / a[k][k]
            for j in range(k, len(a)):
                a[i][j] -= factor * a[k][j]
    return out


def check_horn(trials=5000, seed=2):
    """Proposition 5.2: the matrix, its data and the value of the form."""
    near = Fr(3, 5)
    d = [[(1 if i == j else near if (i - j) % 5 in (1, 4) else 0) + Fr(1, 10)
          for j in range(5)] for i in range(5)]
    assert min(min(row) for row in d) > 0 and min(pivots(d)) > 0
    c = [sum(d[i][i + k] for i in range(5 - k)) for k in range(5)]
    assert c == [Fr(11, 2), Fr(14, 5), Fr(3, 10), Fr(1, 5), Fr(7, 10)]
    value = sum(HORN[i][j] * d[i][j] for i in range(5) for j in range(5))
    assert value == c[0] + 2 * (-c[1] + c[2] + c[3] - c[4]) == Fr(-1, 2)

    rng = random.Random(seed)
    for _ in range(trials):
        x1, x2, x3, x4, x5 = x = [Fr(rng.randint(0, 9)) for _ in range(5)]
        form = sum(HORN[i][j] * x[i] * x[j] for i in range(5) for j in range(5))
        assert form == ((x1 - x2 + x3 + x4 - x5) ** 2
                        + 4 * x2 * x4 + 4 * x3 * (x5 - x4))
        assert form == ((x3 - x2 + x1 + x5 - x4) ** 2
                        + 4 * x2 * x5 + 4 * x1 * (x4 - x5))
        assert form >= 0


def check_chain():
    """Sine vectors attaining the bound of Theorem 4.1."""
    for n in range(2, 41):
        v = [math.sin(j * math.pi / (n + 1)) for j in range(1, n + 1)]
        ratio = sum(a * b for a, b in zip(v, v[1:])) / sum(a * a for a in v)
        assert abs(ratio - math.cos(math.pi / (n + 1))) < 1e-12


def check_figures():
    """Curves and marked points of Figures 1 and 2."""
    k = math.sqrt(0.2 * 0.8)
    assert abs(2 * k / (1 + 2 * k) - 4 / 9) < 1e-12
    assert abs(k / (1 + k) - 2 / 7) < 1e-12
    assert 2 / 7 < 1 / 3 < 4 / 9
    for i in range(0, 101):
        y = i / 600
        assert abs(phi(0.5 + y, y) - 1) < 1e-12
        y = 1 / 6 + i / 300
        assert abs(phi(2 * math.sqrt(max(0.0, y * (1 - 2 * y))), y) - 1) < 1e-12
    assert phi(Fr(2, 3), Fr(1, 3)) == 1


if __name__ == "__main__":
    for check in (check_examples, check_construction, check_resonant_pair,
                  check_horn, check_chain, check_figures):
        check()
        print("passed", check.__name__)
