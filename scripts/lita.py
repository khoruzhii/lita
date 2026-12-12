"""Rational LITA schemes for even N >= 8.

R(N) = N^3/3 + 3*N^2 + 17*N/3 + 4.

Use lita_rank(N) for the count and lita(N).save("scheme.npz") to export.
"""

from array import array
from fractions import Fraction
from itertools import combinations, permutations
import json
from math import gcd, lcm
from pathlib import Path
import sys

import numpy as np


def _check_dimension(N):
    if type(N) is not int or N < 8 or N % 2:
        raise ValueError("N must be an even integer at least 8")


def lita_rank(N):
    _check_dimension(N)
    return (N**3 + 9 * N**2 + 17 * N + 12) // 3


class _Form:
    """A sparse linear form with one positive denominator."""

    __slots__ = ("numerators", "denominator")

    def __init__(self, numerators, denominator=1):
        self.numerators = numerators
        self.denominator = denominator

    @staticmethod
    def sum(forms):
        numerators = {}
        denominator = 1
        for form in forms:
            common = lcm(denominator, form.denominator)
            if common != denominator:
                ratio = common // denominator
                for index in numerators:
                    numerators[index] *= ratio
                denominator = common
            ratio = denominator // form.denominator
            for index, value in form.numerators.items():
                total = numerators.get(index, 0) + ratio * value
                if total:
                    numerators[index] = total
                else:
                    numerators.pop(index, None)
        return _Form(numerators, denominator)

    def __bool__(self):
        return bool(self.numerators)

    def __add__(self, other):
        return _Form.sum((self, other))

    def __sub__(self, other):
        return _Form.sum((self, -other))

    def __neg__(self):
        return self * -1

    def __mul__(self, scalar):
        numerator, denominator = scalar.numerator, scalar.denominator
        if not numerator:
            return _Form({})
        common = gcd(numerator, self.denominator)
        numerator //= common
        denominator *= self.denominator // common
        terms = self.numerators
        if numerator != 1:
            terms = {index: numerator * value for index, value in terms.items()}
        return _Form(terms, denominator)

    __rmul__ = __mul__

    def __truediv__(self, scalar):
        return self * Fraction(1, scalar)


class _Lift:
    """Signed 2 × 2 blocks completed by one index of weight 2 − N/2."""

    def __init__(self, N):
        self.N = N
        self.D = D = N // 2
        self.t = t = D - 2
        self._signed = {}
        self._adjusted = {}

        X = self.signed_entry
        g = (X(0, 0, 0) + X(1, 0, 1) + X(2, 1, 0) + X(3, 1, 1)) / 3
        self.g = g
        self.rho = [X(0, i, i) + X(2, i, i) for i in range(D)]
        self.rho.append(_Form.sum(self.rho) / t)
        self.column0 = [X(2, i, i) + g for i in range(D)]
        self.column1 = [X(3, i, i) - g for i in range(D)]
        closing = _Form.sum(self.column0 + self.column1) / t
        # Choose Y1[D,D] = -g and use closure for the other column.
        self.column1.append(-g - X(1, D, D) - self.rho[D])
        self.column0.append(closing - self.column1[D])

        indices = range(D + 1)
        self.rows = {
            b: [_Form.sum(self.weight(k) * self.entry(b, j, k) for k in indices)
                for j in indices]
            for b in (0, 3)
        }
        self.columns = {
            b: [_Form.sum(self.weight(k) * self.entry(b, k, i) for k in indices)
                for i in indices]
            for b in (0, 3)
        }

    def weight(self, i):
        return -self.t if i == self.D else 1

    def signed_entry(self, block, i, j):
        key = (block, i, j)
        if key in self._signed:
            return self._signed[key]
        D, t = self.D, self.t
        row, column = divmod(block, 2)
        X = self.signed_entry
        if i < D and j < D:
            index = (row * D + i) * self.N + column * D + j
            form = _Form({index: 1 - 2 * column})
        elif i < D:
            form = _Form.sum(X(2 * row + b, i, k) for b in (0, 1) for k in range(D)) / (2 * t)
        elif j < D:
            form = _Form.sum(X(2 * a + column, k, j) for a in (0, 1) for k in range(D)) / (2 * t)
        else:
            form = _Form.sum(X(b, r, s) for b in range(4)
                             for r in range(D) for s in range(D)) / (4 * t**2)
        self._signed[key] = form
        return form

    def entry(self, block, i, j):
        key = (block, i, j)
        if key in self._adjusted:
            return self._adjusted[key]
        x = self.signed_entry(block, i, j)
        if block == 0:
            y = x - self.rho[i] + self.column0[j]
        elif block == 1:
            y = x + self.rho[i] + self.column1[j]
        elif block == 2:
            y = x - self.column0[j]
        else:
            y = x - self.column1[j]
        self._adjusted[key] = y
        return y

    def half_sum(self, block, i, j):
        return (self.rows[block][j] + self.columns[block][i]) / 2


def _triangles(lift):
    Y = lift.entry
    for vertices in combinations(range(lift.D + 1), 3):
        for i, j, k in permutations(vertices):
            wi, wj, wk = map(lift.weight, (i, j, k))
            for b, a, c, sign in ((0, 2, 1, 1), (3, 1, 2, -1)):
                yij, yjk, yki = Y(b, i, j), Y(b, j, k), Y(b, k, i)
                if i < j < k or i > j > k:
                    f = yij + yjk + yki
                    yield wi * f, wj * f, sign * wk * f
                yield (wi * (Y(a, j, k) + Y(c, k, i) - yij),
                       wj * (Y(a, i, j) + Y(c, j, k) - yki),
                       sign * wk * (Y(a, k, i) + Y(c, i, j) - yjk))


def _cyclic(a, b, c, scale=1):
    yield scale * a, b, c
    yield scale * b, c, a
    yield scale * c, a, b


def _ordinary_edges(lift):
    Y, H, g = lift.entry, lift.half_sum, lift.g
    for left, right in combinations(range(lift.D), 2):
        for i, j in ((left, right), (right, left)):
            a, b, c, d = (Y(k, i, j) for k in range(4))
            ap, bp, cp, dp = (Y(k, j, i) for k in range(4))
            ui, uj = Y(1, i, i) + g, Y(1, j, j) + g
            pi = b + cp - g
            # Y2[i,i] + g = 0 removes the singleton corrections.
            # The choice of g also makes pi zero on the edge (0,1).
            yield from _cyclic(-c - d, b + d, 2 * (dp + g - H(3, i, j)))
            if pi:
                yield from _cyclic(c + d, pi, bp + dp + a + c + ui)
            yield from _cyclic(a + c, 2 * (ap + g - H(0, i, j)), a + b)
            if pi:
                yield from _cyclic(-a - c, ap + bp + c + d + uj, pi)


def _boundary_edges(lift):
    Y, H, g = lift.entry, lift.half_sum, lift.g
    s, t = lift.D, lift.t
    a0, c0, d0 = (Y(b, s, s) for b in (0, 2, 3))
    line = Fraction(2 * t, t + 2) * (c0 + g)
    k = Fraction(t + 2, 2)
    for i in range(s):
        a, b, c, d = (Y(j, i, s) for j in range(4))
        ap, bp, cp, dp = (Y(j, s, i) for j in range(4))
        # Shift the forward fourth coordinate to zero.
        a, b, c = a - d, b + d, c + d
        ap, bp, cp, dp = ap + d, bp - d, cp - d, dp + d
        p, r = H(0, i, s) + d, H(3, i, s) + d
        pp, rp = H(0, s, i) - d, H(3, s, i) - d
        u = Y(1, i, i) + g
        tail = 2 * bp + 2 * b + line - 3 * g + u

        yield from _cyclic(2 * (r - b) - line, c, b, -t)
        yield from _cyclic(2 * (ap + g - p), a + b, a + c, -t)
        yield from _cyclic(2 * (rp - g), cp + dp, bp + dp, -t)
        yield from _cyclic(2 * (bp - pp) + line, ap + bp, ap + cp, -t)
        yield from _cyclic(bp + c - g, b - ap - g, tail + cp - a, -t)
        yield from _cyclic(cp + b - g, tail + c - dp, bp - g, t)
        yield from _cyclic(k * b - ap + (k - 1) * (cp - a0) - g,
                           a - bp - line / 2 + g, ap - c + g, 2 * t)
        yield from _cyclic(k * bp + (k - 1) * (c - d0) - g,
                           cp - g, dp - b - line / 2 + g, 2 * t)
        f = ap + a + (t * a0 + g) / (t + 1)
        yield t * (t + 1) * f, f, f
        f = dp + (t * d0 + g) / (t + 1)
        yield -t * (t + 1) * f, f, f


def _center(lift):
    Y, H, g = lift.entry, lift.half_sum, lift.g
    s, t = lift.D, lift.t
    x, y, z = Y(0, s, s) - g, Y(3, s, s) - g, Y(2, s, s) + g
    p, r = H(0, s, s), H(3, s, s)
    h = Fraction(t + 1, t + 2)
    a = Fraction(t**2 * (8 * t**2 + 10 * t + 1), 3 * (t + 1)**2)
    b = Fraction(2 * t**2, t + 1)
    u = -Fraction(t**2, 3 * (t + 1)) * (12 * g + (4 * t**2 + 5 * t + 2) * z)
    yield from _cyclic(u + a * x + b * p, x, x + h * z, -t)
    yield from _cyclic(-u - a * y - b * r, y + h * z, y, -t)

    base = 3 * g + Fraction(2 * t**2 + t + 1, 3 * (t + 2)) * z
    delta = x - y
    total = (1 + 1 / h) * (x + y) + 2 * z
    for i, j in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        f = base + i * delta + j * total
        yield Fraction(-i * j * t**3, 8) * f, f, f


class SparseAxis:
    def __init__(self):
        self.indptr = array("q", [0])
        self.indices = array("i")
        self.numerators = array("q")
        self.denominators = array("q")

    @property
    def rows(self):
        return len(self.indptr) - 1

    @staticmethod
    def _encode(row, denominator, transpose=0):
        if denominator <= 0:
            raise ValueError("the common denominator must be positive")
        entries = row.items()
        if transpose:
            entries = (((i % transpose) * transpose + i // transpose, v) for i, v in entries)
        indices, numerators, denominators = array("i"), array("q"), array("q")
        for index, value in sorted(entries):
            if value:
                factor = gcd(value, denominator)
                indices.append(index)
                numerators.append(value // factor)
                denominators.append(denominator // factor)
        return indices, numerators, denominators

    def _append_encoded(self, row):
        indices, numerators, denominators = row
        self.indices.extend(indices)
        self.numerators.extend(numerators)
        self.denominators.extend(denominators)
        self.indptr.append(len(self.indices))

    def append(self, row, denominator, transpose=0):
        self._append_encoded(self._encode(row, denominator, transpose))

    def arrays(self, name):
        return {
            name + "_indptr": np.frombuffer(self.indptr, dtype=np.int64),
            name + "_indices": np.frombuffer(self.indices, dtype=np.int32),
            name + "_numerators": np.frombuffer(self.numerators, dtype=np.int64),
            name + "_denominators": np.frombuffer(self.denominators, dtype=np.int64),
        }


class Scheme:
    def __init__(self, N):
        _check_dimension(N)
        self.N = N
        self.U, self.V, self.W = (SparseAxis() for _ in range(3))

    @property
    def rank(self):
        return self.U.rows

    def append(self, u, v, w):
        # The third trace factor reads C[j,i] for output coefficient (AB)[i,j].
        rows = (self.U._encode(*u), self.V._encode(*v), self.W._encode(*w, self.N))
        for axis, row in zip((self.U, self.V, self.W), rows):
            axis._append_encoded(row)

    def save(self, path):
        if self.U.rows != self.V.rows or self.U.rows != self.W.rows:
            raise ValueError("the three factor axes must have equal row counts")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for name, axis in zip("uvw", (self.U, self.V, self.W)):
            arrays.update(axis.arrays(name))
        metadata = {
            "coefficient_field": "Q",
            "format": "fmmp.qcsr.v1",
            "rank": self.rank,
            "tensor": [self.N] * 3,
            "is_complete_matrix_multiplication_scheme": True,
            "axis_convention": "U,V read row-major inputs; W writes row-major C=AB.",
            "construction": "LITA weighted aggregation with 26-product boundary and ten-product center",
        }
        arrays["metadata_json"] = np.asarray(json.dumps(metadata, separators=(",", ":")))
        np.savez_compressed(path, **arrays)


def lita(N):
    scheme = Scheme(N)
    lift = _Lift(N)
    for construction in (_triangles, _ordinary_edges, _boundary_edges, _center):
        for factors in construction(lift):
            if not all(factors):
                raise ArithmeticError("unexpected zero factor in " + construction.__name__)
            scheme.append(*((form.numerators, form.denominator) for form in factors))
    if scheme.rank != lita_rank(N):
        raise RuntimeError("internal LITA rank mismatch")
    return scheme


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: python lita.py N [output.npz]")
    N = int(sys.argv[1])
    scheme = lita(N)
    if len(sys.argv) == 3:
        scheme.save(sys.argv[2])
    print(f"N={N} rank={scheme.rank}")
    if len(sys.argv) == 3:
        print(Path(sys.argv[2]))
