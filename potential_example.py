#!/usr/bin/env python3
"""A small instance of the delivery game in which the equilibrium that maximizes the potential (the one that noisy
adjustment selects) is neither the equilibrium with the highest aggregate utility nor the one with the lowest total payment.

Game of the delivery paper: customer i at provider j gets v[i][j] - p_j(m_j), with the tariff p_j(m) = min(beta, beta_j / sqrt(m)).
Exact potential (Theorem 1, equation (8)):  Phi(mu) = sum_i v[i][mu(i)] - sum_j sum_{l=1..m_j} p_j(l).
Aggregate utility:  U(mu) = sum_i v[i][mu(i)] - sum_j m_j p_j(m_j).      Total payment:  R(mu) = sum_j m_j p_j(m_j).
Equilibrium (Definition 1): no customer prefers another provider at the tariff she would pay after switching.

The script enumerates the 32 assignments of one instance with five customers and two providers and prints its equilibria.
"""
import itertools, math

BETA = 10.0                      # tariff cap
BETAS = [6.4, 6.9]               # provider cost parameters
V = [[6.4, 5.1], [9.9, 6.6], [4.7, 7.6], [4.6, 7.4], [7.2, 9.7]]   # v[i][j]: value of provider j to customer i

def p(j, m):
    return min(BETA, BETAS[j] / math.sqrt(m))

rows = []
for mu in itertools.product(range(2), repeat=5):
    m = [mu.count(j) for j in range(2)]
    val = sum(V[i][mu[i]] for i in range(5))
    R = sum(m[j] * p(j, m[j]) for j in range(2) if m[j] > 0)
    phi = val - sum(p(j, l) for j in range(2) for l in range(1, m[j] + 1))
    U = val - R
    equilibrium = all(V[i][1 - mu[i]] - p(1 - mu[i], m[1 - mu[i]] + 1) <= V[i][mu[i]] - p(mu[i], m[mu[i]]) + 1e-12 for i in range(5))
    utilities = [round(V[i][mu[i]] - p(mu[i], m[mu[i]]), 3) for i in range(5)]
    rows.append((phi, U, R, mu, equilibrium, utilities))

best_phi = max(rows)[0]
print('Tariffs p_1(m), m = 1..5:', [round(p(0, m), 3) for m in range(1, 6)])
print('Tariffs p_2(m), m = 1..5:', [round(p(1, m), 3) for m in range(1, 6)])
print()
print('Equilibria (provider of customers 1..5; potential; aggregate utility; total payment; individual utilities):')
for phi, U, R, mu, eq, ut in sorted(rows, reverse=True):
    if eq:
        tag = '   <- maximizer of the potential' if abs(phi - best_phi) < 1e-12 else ''
        print('  ', tuple(j + 1 for j in mu), ' Phi = %7.3f   U = %7.3f   R = %7.3f  ' % (phi, U, R), ut, tag)
eqs = [r for r in rows if r[4]]
print()
print('Highest aggregate utility among equilibria: %.3f; lowest total payment among equilibria: %.3f' % (max(r[1] for r in eqs), min(r[2] for r in eqs)))
top = max(rows)
assert top[4], 'the maximizer of the potential is an equilibrium (Theorem 1 (ii))'
assert top[1] < max(r[1] for r in eqs) - 1e-6 and top[2] > min(r[2] for r in eqs) + 1e-6
print('The maximizer of the potential is neither the utility-maximizing nor the payment-minimizing equilibrium.')
