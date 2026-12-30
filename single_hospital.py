"""
Single-hospital check: what do the two immediacy restrictions of the paper cost?

Independent numerical check written in December 2026. It is not the replication package of the paper
(Dynamic Multi-Hospital Kidney Exchange: Coordination Costs, Complementarities, and Threshold Policies; see README).

Three planners for ONE hospital, event probabilities and discounting as in the paper:
  J8 : Assumptions 6, 7, 8 of the paper (over-demanded pairs matched on arrival; immediate clearing of reciprocal pairs)
  J  : Assumptions 6, 7 only (an arriving reciprocal pair may be retained next to its stored reciprocal)
  U  : nothing restricted: over-demanded pairs may be stored, and stored pairs may be matched at any epoch
       (the setting of the companion paper, Optimal Dynamic Matching under Local Compatibility)

Reproduces the single-hospital numbers of the paper's online appendix, Section II:
  own-clock discount 0.999 : unrestricted value 621.8, cost of immediate clearing 1.118
  own-clock discount 0.9980: unrestricted value 310.3, cost of immediate clearing 0.844

Usage:  python3 single_hospital.py            (baseline calibration; about 2 minutes)
        python3 single_hospital.py uk         (UK registry calibration of Section 4.8)
"""
import sys, time
import numpy as np


def weights(name="base"):
    """Event probabilities (OD_AB, A-B, B-A, OD_BA)."""
    if name == "uk":                      # Table 8 of the paper, right-hand column
        w = np.array([0.191, 0.158, 0.242, 0.409])
    else:                                 # notes to Table 4: reciprocal 0.05, 0.03; over-demanded derived from blood-type frequencies
        pc, qO, qA, qB, qAB = 0.11, 0.45, 0.40, 0.11, 0.04
        w = np.array([pc * (qB * qO + qAB * qA + 0.5 * qAB * qO), 0.05, 0.03, pc * (qA * qO + qAB * qB + 0.5 * qAB * qO)])
    return w / w.sum()


def run_J(p, delta, A, B, a8, sweeps):
    """Assumption 6 imposed. State W[a, b] = (stored A-B, stored B-A). a8 = impose Assumption 8."""
    p1, p2, p3, p4 = p
    W = np.zeros((A + 1, B + 1))
    for _ in range(sweeps):
        v1 = 2 + W; v1[1:] = np.maximum(v1[1:], 3 + W[:-1])     # OD_AB: baseline two-way, or three-way with a stored A-B
        v2 = W.copy(); v2[:-1] = W[1:]                          # A-B: retain (lost at the cap)
        if a8: v2[:, 1:] = 2 + W[:, :-1]                        #      must clear if a B-A is stored
        else:  v2[:, 1:] = np.maximum(v2[:, 1:], 2 + W[:, :-1])
        v3 = W.copy(); v3[:, :-1] = W[:, 1:]                    # B-A: mirror image
        if a8: v3[1:, :] = 2 + W[:-1, :]
        else:  v3[1:, :] = np.maximum(v3[1:, :], 2 + W[:-1, :])
        v4 = 2 + W; v4[:, 1:] = np.maximum(v4[:, 1:], 3 + W[:, :-1])   # OD_BA
        W = delta * (p1 * v1 + p2 * v2 + p3 * v3 + p4 * v4)
    return W


def closure(W, rounds=3):
    """Exchanges among stored pairs (allowed in U only)."""
    V = W
    for _ in range(rounds):
        c = V.copy()
        c[1:] = np.maximum(c[1:], 2 + V[:-1])                                   # stored OD_AB takes the baseline two-way
        c[1:, 1:] = np.maximum(c[1:, 1:], 3 + V[:-1, :-1])                      # stored OD_AB + stored A-B
        c[:, 1:, 1:] = np.maximum(c[:, 1:, 1:], 2 + V[:, :-1, :-1])             # stored A-B + stored B-A
        c[:, :, 1:, 1:] = np.maximum(c[:, :, 1:, 1:], 3 + V[:, :, :-1, :-1])    # stored B-A + stored OD_BA
        c[..., 1:] = np.maximum(c[..., 1:], 2 + V[..., :-1])                    # stored OD_BA takes the baseline two-way
        V = c
    return V


def run_U(p, delta, Y, A, B, Z, sweeps):
    """Nothing restricted. State W[y, a, b, z] = (stored OD_AB, A-B, B-A, OD_BA)."""
    p1, p2, p3, p4 = p
    W = np.zeros((Y + 1, A + 1, B + 1, Z + 1))
    for _ in range(sweeps):
        V = closure(W)
        v1 = 2 + V; v1[:-1] = np.maximum(v1[:-1], V[1:]); v1[:, 1:] = np.maximum(v1[:, 1:], 3 + V[:, :-1])
        v2 = V.copy(); v2[:, :-1] = V[:, 1:]
        v2[:, :, 1:] = np.maximum(v2[:, :, 1:], 2 + V[:, :, :-1]); v2[1:] = np.maximum(v2[1:], 3 + V[:-1])
        v3 = V.copy(); v3[:, :, :-1] = V[:, :, 1:]
        v3[:, 1:] = np.maximum(v3[:, 1:], 2 + V[:, :-1]); v3[..., 1:] = np.maximum(v3[..., 1:], 3 + V[..., :-1])
        v4 = 2 + V; v4[..., :-1] = np.maximum(v4[..., :-1], V[..., 1:]); v4[:, :, 1:] = np.maximum(v4[:, :, 1:], 3 + V[:, :, :-1])
        W = delta * (p1 * v1 + p2 * v2 + p3 * v3 + p4 * v4)
    return W


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "base"
    p = tuple(weights(name))
    caps_U = (8, 45, 25, 3) if name == "base" else (12, 15, 15, 12)
    own_clock = (0.999 / 2) / (1 - 0.999 / 2)          # discount between one hospital's own events when the system discount is 0.999
    for label, delta, sweeps in (("pooled hospital, discount 0.999 per event", 0.999, 20000), ("one autarkic hospital, own-clock discount 0.9980", own_clock, 14000)):
        t = time.time()
        B0 = 2 * (p[0] + p[3]) * delta / (1 - delta)   # baseline stream of over-demanded two-way exchanges
        j8 = run_J(p, delta, 60, 60, True, sweeps)[0, 0] - B0
        j = run_J(p, delta, 60, 60, False, sweeps)[0, 0] - B0
        u = run_U(p, delta, *caps_U, sweeps)[0, 0, 0, 0] - B0
        print(f"{name}: {label}")
        print(f"   incremental value at empty pools:  J8 {j8:.4f}   J {j:.4f}   U {u:.4f}   ({time.time()-t:.0f}s)")
        print(f"   cost of Assumption 8 given 6 (J - J8): {j-j8:.4f} = {100*(j-j8)/j:.3f}% of J")
        print(f"   both restrictions together (U - J8):   {u-j8:.4f} = {100*(u-j8)/u:.3f}% of U", flush=True)
