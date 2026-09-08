"""P-square streaming quantile estimator (Jain & Chlamtac, 1985).

Estimates a single quantile from a stream using five markers, so memory is constant per
estimator regardless of how many observations pass through. One instance per monitored
feature keeps RBULTControlChart at O(D) — a reservoir would make it O(D * W), the same
order as the sliding-window baseline it is meant to beat.
"""
import numpy as np


class P2Quantile:
    """Constant-memory estimator of the p-th quantile of a stream."""

    __slots__ = ('p', '_q', '_n', '_np', '_dn', '_count', '_init')

    def __init__(self, p: float):
        self.p = float(p)
        self._q = []           # marker heights
        self._n = None         # marker positions
        self._np = None        # desired marker positions
        self._dn = None        # desired-position increments
        self._count = 0
        self._init = False

    def update(self, x: float) -> None:
        x = float(x)
        self._count += 1

        if not self._init:
            self._q.append(x)
            if len(self._q) < 5:
                return
            self._q.sort()
            p = self.p
            self._q = list(self._q)
            self._n = [0, 1, 2, 3, 4]
            self._np = [0.0, 2.0 * p, 4.0 * p, 2.0 + 2.0 * p, 4.0]
            self._dn = [0.0, p / 2.0, p, (1.0 + p) / 2.0, 1.0]
            self._init = True
            return

        q, n, npos, dn = self._q, self._n, self._np, self._dn

        # locate the cell containing x, stretching the extremes when needed
        if x < q[0]:
            q[0] = x
            k = 0
        elif x >= q[4]:
            q[4] = x
            k = 3
        else:
            k = 0
            for i in range(4):
                if q[i] <= x < q[i + 1]:
                    k = i
                    break

        for i in range(k + 1, 5):
            n[i] += 1
        for i in range(5):
            npos[i] += dn[i]

        # adjust the three interior markers toward their desired positions
        for i in range(1, 4):
            d = npos[i] - n[i]
            if (d >= 1 and n[i + 1] - n[i] > 1) or (d <= -1 and n[i - 1] - n[i] < -1):
                s = 1 if d >= 0 else -1
                # parabolic prediction
                a = s / (n[i + 1] - n[i - 1])
                b = (n[i] - n[i - 1] + s) * (q[i + 1] - q[i]) / (n[i + 1] - n[i])
                c = (n[i + 1] - n[i] - s) * (q[i] - q[i - 1]) / (n[i] - n[i - 1])
                qi = q[i] + a * (b + c)
                if not (q[i - 1] < qi < q[i + 1]):
                    # fall back to linear when the parabola leaves the bracket
                    qi = q[i] + s * (q[i + s] - q[i]) / (n[i + s] - n[i])
                q[i] = qi
                n[i] += s

    def update_many(self, xs) -> None:
        for x in np.asarray(xs, dtype=float).ravel():
            self.update(x)

    @property
    def count(self) -> int:
        return self._count

    def value(self, default: float = None):
        """Current quantile estimate, or `default` before five observations arrive."""
        if not self._init:
            if not self._q:
                return default
            return float(np.quantile(self._q, self.p))
        return float(self._q[2])
