"""Wheel slip: odometry that counts too much distance on slippery patches.

Slipping once leaves a lasting mistake, because odometry adds up every small step. So the
whole drive is worked through again, with the steps on slippery patches made too long.
"""

import numpy as np


def matrix(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def compose(a, b):
    return a[0] + matrix(a[1]) @ b[0], multiply(a[1], b[1])


def inverse(a):
    q = a[1] * (-1, -1, -1, 1)
    return -(matrix(q) @ a[0]), q


def stretch(step, factor):
    """A small movement made `factor` times as big, in distance and in turning."""
    p, q = step
    q = -q if q[3] < 0 else q
    size = np.linalg.norm(q[:3])
    if size < 1e-12:
        return p * factor, q
    half = np.arctan2(size, q[3]) * factor
    return p * factor, np.append(q[:3] / size * np.sin(half), np.cos(half))


class Slip:
    """What to add to odometry at any time, for one amount of slip."""

    def __init__(self, t, p, q, patches, factor):
        """t in ns (sorted), p and q the odometry; patches are (begin, end) times in ns."""
        self.t, self.patches, self.factor = np.asarray(t, np.int64), patches, factor
        n = len(self.t)
        self.p, self.q = np.zeros((n, 3)), np.tile([0.0, 0, 0, 1], (n, 1))
        middle = (self.t[:-1] + self.t[1:]) // 2
        wet = self.slipping(middle)
        total = np.zeros(3), np.array([0.0, 0, 0, 1])
        self.extra_m = 0.0
        for k in range(n - 1):
            if wet[k]:  # elsewhere the mistake made so far simply stays as it is
                old, new = (p[k], q[k]), (p[k + 1], q[k + 1])
                step = compose(inverse(old), new)
                wrong = compose(compose(total, old), stretch(step, factor))
                total = compose(wrong, inverse(new))
                total = total[0], total[1] / np.linalg.norm(total[1])
                self.extra_m += (factor - 1) * float(np.linalg.norm(step[0]))
            self.p[k + 1], self.q[k + 1] = total

    def slipping(self, t):
        t = np.asarray(t, np.int64)
        out = np.zeros(t.shape, bool)
        for begin, end in self.patches:
            out |= (t >= begin) & (t < end)
        return out

    def correction(self, t):
        """The pose to put in front of the true odometry at time t."""
        k = int(np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 1))
        if k + 1 >= len(self.t) or t <= self.t[0]:
            return self.p[k], self.q[k]
        part = (t - self.t[k]) / (self.t[k + 1] - self.t[k])
        a, b = self.q[k], self.q[k + 1]
        q = (1 - part) * a + part * (b if a @ b >= 0 else -b)
        return self.p[k] + part * (self.p[k + 1] - self.p[k]), q / np.linalg.norm(q)

    def apply(self, t, pose):
        return compose(self.correction(t), pose)
