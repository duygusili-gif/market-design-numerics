"""
Two-hospital model of the paper in net-position form (Assumptions 6, 7, 8), with an optional relaxation of
Assumption 6 for the abundant class: an arriving OD_AB pair may be HELD (y1, y2 = pairs held at h1, h2) and matched later.

Independent numerical check written in December 2026. It is not the replication package of the paper
(Dynamic Multi-Hospital Kidney Exchange: Coordination Costs, Complementarities, and Threshold Policies; see README).

State V[x1 + N, x2 + N, y1, y2]; x_i = net position of hospital i (A-B stock if positive, B-A stock if negative).
Running this file checks the constrained model (no holding) against numbers reported in the paper:
  welfare gain over autarky (Table 6 and text): +0.18% (c=0), +0.18% (0.01), +0.17% (0.05), +0.15% (0.1), +0.07% (0.5), 0 (1.0)
  trigger states in the window |x_i| <= 45 (Section 4.3): 5,748 (c=0), 3,980 (c=0.1), 114 (c=1.0)
  inter-hospital three-way at cross-type states (Table 5): 99.9% (c=0.1), 97.7% (c=0.5), 0.0% (c=1.0)

Usage:  python3 two_hospital.py        (about 3 minutes)
"""
import numpy as np, sys, time
NEG = -1e18

def sh(V, axis, d, reflect):
    """A[idx] = V[idx + d] along axis; outside the grid: same state (reflect) or infeasible."""
    A = np.empty_like(V)
    src = [slice(None)] * 4; dst = [slice(None)] * 4; edge = [slice(None)] * 4
    if d == 1:
        dst[axis] = slice(0, -1); src[axis] = slice(1, None); edge[axis] = slice(-1, None)
    else:
        dst[axis] = slice(1, None); src[axis] = slice(0, -1); edge[axis] = slice(0, 1)
    A[tuple(dst)] = V[tuple(src)]
    A[tuple(edge)] = V[tuple(edge)] if reflect else NEG
    return A

def weights():
    w = np.array([0.11 * (0.11*0.45 + 0.04*0.40 + 0.5*0.04*0.45), 0.05, 0.03, 0.11 * (0.40*0.45 + 0.04*0.11 + 0.5*0.04*0.45)])
    return w / w.sum()          # (OD_AB, A-B, B-A, OD_BA)

class Model:
    def __init__(self, c, N, Y, delta=0.999, p=None, hold=True, inter=True, later=True, tilt=0.0):
        self.c, self.N, self.Y, self.delta = c, N, Y, delta
        self.later = later            # held OD_AB pairs may also be matched at later epochs without the arriving pair
        self.p = weights() if p is None else np.asarray(p, float)
        self.hold = hold and Y > 0
        self.inter = inter
        a = tilt                      # compositional asymmetry of Section 4.7: h1 gets (1+a)/2 of A-B and (1-a)/2 of B-A arrivals
        self.q = {"ODAB": (0.5 * self.p[0], 0.5 * self.p[0]), "ODBA": (0.5 * self.p[3], 0.5 * self.p[3]),
                  "AB": ((1 + a) / 2 * self.p[1], (1 - a) / 2 * self.p[1]), "BA": ((1 - a) / 2 * self.p[2], (1 + a) / 2 * self.p[2])}
        xs = np.arange(-N, N + 1)
        self.X = [xs[:, None, None, None], xs[None, :, None, None]]
        self.B0 = 2 * (self.p[0] + self.p[3]) * delta / (1 - delta)

    def closure(self, V):
        if not (self.hold and self.later): return V
        c = self.c
        for _ in range(2):
            W = V.copy()
            for i in (0, 1):
                j = 1 - i
                rel = sh(V, 2 + i, -1, False)                      # one stored OD_AB at h_i leaves
                W = np.maximum(W, 2 + rel)                          # baseline two-way with an under-demanded pair
                W = np.maximum(W, np.where(self.X[i] > 0, 3 + sh(rel, i, -1, True), NEG))          # own stored A-B
                if self.inter:
                    W = np.maximum(W, np.where(self.X[j] > 0, 3 - c + sh(rel, j, -1, True), NEG))  # partner's stored A-B
            V = W
        return V

    def options(self, V, ev, i):
        """Action values (dict name -> array) for event ev at hospital i, evaluated on V."""
        c = self.c; j = 1 - i; X = self.X; o = {}
        if ev == "AB":
            o["own"] = sh(V, i, +1, True) + 2.0 * (X[i] < 0)                  # retain, or intra two-way with stored B-A
            if self.inter: o["inter2"] = np.where(X[j] < 0, 2 - c + sh(V, j, +1, True), NEG)
            if self.hold:
                o["od_own"] = 3 + sh(V, 2 + i, -1, False)                       # three-way with OD_AB held at own hospital
                if self.inter: o["od_inter"] = 3 - c + sh(V, 2 + j, -1, False)
        elif ev == "BA":
            o["own"] = sh(V, i, -1, True) + 2.0 * (X[i] > 0)
            if self.inter: o["inter2"] = np.where(X[j] > 0, 2 - c + sh(V, j, -1, True), NEG)
        elif ev == "ODAB":
            o["base"] = 2 + V
            o["intra3"] = np.where(X[i] > 0, 3 + sh(V, i, -1, True), NEG)
            if self.inter: o["inter3"] = np.where(X[j] > 0, 3 - c + sh(V, j, -1, True), NEG)
            if self.hold: o["hold"] = sh(V, 2 + i, +1, False)
        elif ev == "ODBA":
            o["base"] = 2 + V
            o["intra3"] = np.where(X[i] < 0, 3 + sh(V, i, +1, True), NEG)
            if self.inter: o["inter3"] = np.where(X[j] < 0, 3 - c + sh(V, j, +1, True), NEG)
        return o

    def bellman(self, W):
        V = self.closure(W)
        out = np.zeros_like(W)
        for ev in ("ODAB", "AB", "BA", "ODBA"):
            for i in (0, 1):
                if self.q[ev][i] == 0.0: continue
                o = self.options(V, ev, i)
                best = None
                for a in o.values():
                    best = a if best is None else np.maximum(best, a)
                out += self.q[ev][i] * best
        return self.delta * out

    def solve(self, sweeps, W0=None, verbose=False):
        nx = 2 * self.N + 1
        W = np.zeros((nx, nx, self.Y + 1, self.Y + 1)) if W0 is None else W0.copy()
        t = time.time()
        for k in range(sweeps):
            Wn = self.bellman(W)
            if verbose and (k + 1) % 5000 == 0:
                print(f"   sweep {k+1}: sup change {np.abs(Wn - W).max():.2e} ({time.time()-t:.0f}s)", flush=True)
            W = Wn
        self.W = W
        return W

    def empty(self):
        return self.W[self.N, self.N, 0, 0] - self.B0

if __name__ == "__main__":
    # validation of the constrained model (no holding) against numbers reported in the paper
    N = 50
    res = {}
    for c in (2.0, 0.0, 0.01, 0.05, 0.1, 0.5, 1.0):
        m = Model(c, N, 0, hold=False); m.solve(30000); res[c] = m
        print(f"c={c}: incremental value at empty pools {m.empty():.6f}   total {m.W[N,N,0,0]:.6f}", flush=True)
    aut = res[2.0].empty(); autT = res[2.0].W[N, N, 0, 0]
    print(f"autarky (c=2) incremental value {aut:.6f}; twice the single-hospital value of single_hospital.py (309.4976) is {2 * 309.497622:.6f}")
    for c in (0.0, 0.01, 0.05, 0.1, 0.5, 1.0):
        g = res[c].empty() - aut
        print(f"c={c}: gain over autarky {g:.4f} = {100*g/aut:.3f}% of incremental autarky value, {100*g/autT:.3f}% of total autarky value")
    # trigger region: states in |x_i| <= 45 where an inter-hospital action upon a reciprocal arrival is strictly optimal
    for c in (0.0, 0.1, 1.0):
        m = res[c]; V = m.W; cnt = np.zeros(V.shape, bool)
        for ev in ("AB", "BA"):
            for i in (0, 1):
                o = m.options(V, ev, i)
                cnt |= (o["inter2"] > o["own"] + 1e-9)
        w = cnt[5:-5, 5:-5, 0, 0]
        print(f"c={c}: trigger states in window |x|<=45: {int(w.sum())}")
    for c in (0.1, 0.5, 1.0):
        m = res[c]; V = m.W; o = m.options(V, "ODAB", 0)
        xs = np.arange(-N, N + 1)
        reg = (xs[:, None] <= 0) & (xs[None, :] > 0)
        best_inter = (o["inter3"] > np.maximum(o["base"], o["intra3"]) + 1e-9)[:, :, 0, 0]
        print(f"c={c}: OD_AB at h1, cross-type states (x1<=0<x2): inter three-way optimal at {100*best_inter[reg].mean():.1f}%")
