"""
What changes in the two-hospital model if an arriving over-demanded pair of the abundant class (OD_AB) may be HELD?

A variant that is NOT in the paper: an exploratory check written in December 2026 of what the assumption costs.
Treat its numbers as unverified until they are replicated.

Compares two planners on the same grid, from empty pools:
  "paper"   : Assumptions 6, 7, 8 (the constrained model of Section 4)
  "holding" : Assumptions 7 and 8 kept; an arriving OD_AB pair may be held at its hospital and is matched with a later
              arriving A-B pair (own hospital: 3 transplants; other hospital: 3 - c). OD_BA pairs are never held.
and, for each, the autarky planner (no inter-hospital action) facing the same arrivals.

Usage:  python3 two_hospital_holding.py <c> [tilt]      e.g.  python3 two_hospital_holding.py 0.1
                                                              python3 two_hospital_holding.py 0.1 0.5   (asymmetry a of Section 4.7)
Each call takes roughly 20 to 25 minutes on a laptop (grid |x_i| <= 50, up to 3 pairs held per hospital).
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from two_hospital import Model

# order of preference among actions; a later action is chosen only if it beats the earlier ones by more than the tolerance
PREF = {"AB": ["own", "od_own", "od_inter", "inter2"], "BA": ["own", "inter2"],
        "ODAB": ["intra3", "base", "hold", "inter3"], "ODBA": ["intra3", "base", "inter3"]}
INTER = ("inter2", "inter3", "od_inter")


def policy(m, ev, i, tol=1e-9):
    o = m.options(m.W, ev, i)
    names = [a for a in PREF[ev] if a in o]
    best = o[names[0]].copy(); arg = np.zeros(best.shape, np.int8)
    for k, a in enumerate(names[1:], 1):
        better = o[a] > best + tol
        arg[better] = k; best = np.where(better, o[a], best)
    return names, arg


def next_index(m, ev, i, names, arg):
    nx = 2 * m.N + 1; Yn = m.Y + 1
    idx = np.indices((nx, nx, Yn, Yn)); j = 1 - i
    move = {("AB", "own"): (i, +1), ("AB", "inter2"): (j, +1), ("AB", "od_own"): (2 + i, -1), ("AB", "od_inter"): (2 + j, -1),
            ("BA", "own"): (i, -1), ("BA", "inter2"): (j, -1),
            ("ODAB", "base"): None, ("ODAB", "intra3"): (i, -1), ("ODAB", "inter3"): (j, -1), ("ODAB", "hold"): (2 + i, +1),
            ("ODBA", "base"): None, ("ODBA", "intra3"): (i, +1), ("ODBA", "inter3"): (j, +1)}
    new = [a.copy() for a in idx]
    for k, a in enumerate(names):
        mv = move[(ev, a)]
        if mv is None: continue
        ax, d = mv; sel = arg == k
        new[ax][sel] = np.clip(new[ax][sel] + d, 0, nx - 1 if ax < 2 else m.Y)
    return np.ravel_multi_index(tuple(new), (nx, nx, Yn, Yn)).ravel()


def shares(m, steps=16000):
    """Discounted share of all arrivals resolved by each (event, action), from empty pools, under the computed policy."""
    nx = 2 * m.N + 1; Yn = m.Y + 1; n = nx * nx * Yn * Yn
    tabs = []
    for ev in ("ODAB", "AB", "BA", "ODBA"):
        for i in (0, 1):
            names, arg = policy(m, ev, i)
            tabs.append((ev, names, arg.ravel(), next_index(m, ev, i, names, arg), m.q[ev][i]))
    dist = np.zeros(n); dist[np.ravel_multi_index((m.N, m.N, 0, 0), (nx, nx, Yn, Yn))] = 1.0
    out = {}; w = 1.0; tot = 0.0
    for _ in range(steps):
        new = np.zeros(n)
        for ev, names, arg, nxt, q in tabs:
            for k, a in enumerate(names):
                out[(ev, a)] = out.get((ev, a), 0.0) + w * q * dist[arg == k].sum()
            new += q * np.bincount(nxt, weights=dist, minlength=n)
        tot += w; dist = new; w *= m.delta
    return {k: v / tot for k, v in out.items()}


def describe(label, m, N):
    xs = np.arange(-N, N + 1); win = (np.abs(xs)[:, None] <= N - 5) & (np.abs(xs)[None, :] <= N - 5)
    names, arg = policy(m, "ODAB", 0); a = arg[:, :, 0, 0]
    regs = {"own A-B in stock (x1>0)": (xs[:, None] > 0) & (xs[None, :] >= -N), "only partner has A-B (x1<=0<x2)": (xs[:, None] <= 0) & (xs[None, :] > 0),
            "neither has A-B (x1,x2<=0)": (xs[:, None] <= 0) & (xs[None, :] <= 0)}
    print(f"   {label}: action for an OD_AB arrival at h1 with nothing held, share of grid states in the window")
    for rn, reg in regs.items():
        reg = reg & win
        print(f"        {rn}: " + ", ".join(f"{nm} {100*(a[reg]==k).mean():.1f}%" for k, nm in enumerate(names)))
    trig = np.zeros(win.shape, bool)
    for ev in ("AB", "BA"):
        for i in (0, 1):
            nm, ar = policy(m, ev, i)
            trig |= (ar[:, :, 0, 0] == nm.index("inter2"))
    print(f"   {label}: reciprocal two-way trigger states in the window: {int((trig & win).sum())}")
    s = shares(m); inter = sum(v for (ev, ac), v in s.items() if ac in INTER)
    print(f"   {label}: on-path shares of all arrivals (%): " + ", ".join(f"{ev}:{ac} {100*v:.3f}" for (ev, ac), v in sorted(s.items()) if v > 5e-7))
    print(f"   {label}: inter-hospital share of arrivals {100*inter:.3f}%", flush=True)


def run(c, tilt=0.0, N=50, Y=3, sweeps=30000):
    t = time.time()
    lift = 2.0 * (np.arange(Y + 1)[None, None, :, None] + np.arange(Y + 1)[None, None, None, :])
    tot = lambda m: m.W[N, N, 0, 0]
    res = {}
    for inter in (True, False):
        p = Model(c, N, 0, hold=False, inter=inter, tilt=tilt); p.solve(sweeps)
        h = Model(c, N, Y, hold=True, inter=inter, later=False, tilt=tilt); h.solve(sweeps, W0=p.W + lift)   # warm start
        res[inter] = (p, h)
        print(f"c={c} tilt={tilt} {'cooperative' if inter else 'autarky'}: total value at empty pools  paper {tot(p):.4f}   holding {tot(h):.4f}   ({time.time()-t:.0f}s)", flush=True)
    (pc, hc), (pa, ha) = res[True], res[False]
    B0 = pc.B0
    print(f"   welfare gain of cooperation over autarky (percent of total autarky value):  paper {100*(tot(pc)-tot(pa))/tot(pa):.3f}%   holding {100*(tot(hc)-tot(ha))/tot(ha):.3f}%")
    print(f"   cost of Assumption 6 at empty pools (holding - paper): {tot(hc)-tot(pc):.4f} = {100*(tot(hc)-tot(pc))/(tot(hc)-B0):.3f}% of incremental value, {100*(tot(hc)-tot(pc))/tot(hc):.3f}% of total value")
    describe("paper  ", pc, N); describe("holding", hc, N)
    return res


if __name__ == "__main__":
    c = float(sys.argv[1]); tilt = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    extra = [int(x) for x in sys.argv[3:6]]          # optional: N, Y, sweeps (for quick tests)
    run(c, tilt, *extra)
