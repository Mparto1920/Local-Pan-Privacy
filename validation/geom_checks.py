"""Falsification checks for the 'privacy-domain geometry' proposal (X_s domains)."""
import itertools, math
import numpy as np
rng = np.random.default_rng(7)

def G_brute(a, X):
    best = 0.0
    for x in X:
        for xp in X:
            best = max(best, abs(np.dot(np.array(x) - np.array(xp), a)))
    return best

def Xs(T, s):
    return [x for x in itertools.product([0, 1], repeat=T) if sum(x) <= s]

def G_tops(a, s):
    pos = sorted([v for v in a if v > 0], reverse=True)[:s]
    neg = sorted([-v for v in a if v < 0], reverse=True)[:s]
    return sum(pos) + sum(neg)

# ---------- Check 1: top-s formula for G_{X_s} ----------
worst = 0.0
for T in [2, 3, 4, 5, 6]:
    for s in range(1, T + 1):
        X = Xs(T, s)
        for _ in range(200):
            a = rng.normal(size=T) * rng.choice([0.1, 1, 3])
            if rng.random() < 0.3:
                a[rng.random(T) < 0.5] = 0.0      # ties / zeros
            if rng.random() < 0.2:
                a = np.abs(a)                     # all positive
            worst = max(worst, abs(G_brute(a, X) - G_tops(a, s)))
print("Check 1  max |G_brute - G_top-s| over T<=6, all s, random a (incl. ties, zeros, one-signed):", worst)

# ---------- Check 2: exact X_s parameter of per-step RR at level eta ----------
def perstep_param(T, s, eta):
    best = 0
    for signs in itertools.product([-1, 1], repeat=T):
        best = max(best, G_tops(eta * np.array(signs), s))
    return best
ok = True
for T in range(1, 8):
    for s in range(1, T + 2):
        for eta in [0.1, 0.37, 1.0]:
            if abs(perstep_param(T, s, eta) - eta * min(2 * s, T)) > 1e-12:
                ok = False; print("FAIL", T, s, eta)
print("Check 2  exact X_s-parameter of per-step RR(eta) equals eta*min(2s,T):", ok)

# ---------- Check 3: pathwise energy bound sum_t (e^{a_t}-1)^2 <= (e^eps-1)^2 + T(e^{eps/s}-1)^2 ----------
viol = 0; tight = 0.0
for T in [3, 5, 8, 12]:
    for s in [1, 2, 3, 4]:
        if s > T: continue
        for eps in [0.3, 1.0]:
            for _ in range(3000):
                a = rng.normal(size=T) * rng.choice([0.2, 1.0])
                k = int(rng.integers(1, T + 1)); a[rng.permutation(T)[k:]] = 0.0   # random sparsity
                g = G_tops(a, s)
                if g == 0: continue
                a = a * (eps / g)                              # put a on the boundary G = eps
                energy = float(np.sum((np.exp(a) - 1) ** 2))
                bound = (math.exp(eps) - 1) ** 2 + T * (math.exp(eps / s) - 1) ** 2
                if energy > bound + 1e-9: viol += 1
                tight = max(tight, energy / bound)
print("Check 3  violations of pathwise energy bound:", viol, "; max energy/bound ratio seen:", round(tight, 3))

# analytic energies of the two mechanisms (per device, per unit T^2): chi^2 = energy / T^2
def chi2_sampling(T, eps):  return (math.exp(eps) - 1) ** 2 / (math.exp(eps) * T ** 2)
def chi2_perstep(T, s, eps):
    eta = eps / min(2 * s, T)
    return (math.exp(eta) - 1) ** 2 / (math.exp(eta) * T)
for T in [4, 16, 64, 256]:
    for eps in [1.0]:
        row = []
        for s in [1, 2, 4, 8, 16]:
            if s > T: break
            row.append((s, round(chi2_perstep(T, s, eps) / chi2_sampling(T, eps), 3)))
        print(f"T={T}: chi2(per-step at eps/min(2s,T)) / chi2(sampling) by s:", row, "   crossover predicted near s = sqrt(T)/2 =", round(math.sqrt(T) / 2, 2))
