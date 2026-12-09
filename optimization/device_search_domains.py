"""
Adversarial search over adaptive tree devices for a general privacy domain X (given as a list of binary
streams). Maximizes chi^2(Q_1||Q_0) subject to the exact per-leaf constraint max_{x,x'} |<x-x', a(leaf)>| <= eps.
Also reports the energy sum_t E_{Q0}[D_t^2] = T^2 chi^2 for comparison with the dynamic lemma bound
e^{2 eps}(e^eps - 1)^2 (applicable when the all-ones stream is in X) and with the predicted mechanisms.
Proof-validation tool only.
"""
import itertools, math, sys, time
import numpy as np
from scipy.optimize import minimize
np.seterr(all="ignore")

def build(T, A):
    nodes = {}
    for t in range(T):
        for h in itertools.product(range(A), repeat=t):
            nodes[h] = len(nodes)
    leaves = list(itertools.product(range(A), repeat=T))
    node_idx = np.array([[nodes[leaf[:t]] for t in range(T)] for leaf in leaves])
    out_idx = np.array([[leaf[t] for t in range(T)] for leaf in leaves])
    return nodes, len(nodes), node_idx, out_idx

class Problem:
    def __init__(self, T, A, Dmat, eps):
        self.T, self.A, self.D, self.eps = T, A, Dmat, eps
        self.nodes, self.nn, self.node_idx, self.out_idx = build(T, A)
        self.n = self.nn * 2 * A
    def probs(self, theta):
        th = theta.reshape(self.nn, 2, self.A); th = th - th.max(axis=2, keepdims=True)
        e = np.exp(th); p = e / e.sum(axis=2, keepdims=True); return np.clip(p, 1e-9, 1.0)
    def stats(self, theta):
        P = self.probs(theta); logP = np.log(P)
        l0 = logP[self.node_idx, 0, self.out_idx]; l1 = logP[self.node_idx, 1, self.out_idx]
        a = l1 - l0; q0 = np.exp(l0.sum(axis=1)); L = np.exp(a).mean(axis=1)
        chi2 = float(np.sum(q0 * (L - 1) ** 2))
        G = np.max(np.abs(a @ self.D.T), axis=1)          # per leaf
        energy = float(np.sum(q0 * np.sum((np.exp(a) - 1) ** 2, axis=1)))
        return chi2, G, energy
    def seed_perstep(self, eta):
        th = np.zeros((self.nn, 2, self.A)); q = 1/(1+math.exp(eta))
        th[:,0,0] = math.log(1-q); th[:,0,1] = math.log(q); th[:,1,0] = math.log(q); th[:,1,1] = math.log(1-q)
        if self.A > 2: th[:,:,2:] = -12.0
        return th.reshape(-1)
    def seed_lastonly(self, eta):
        th = np.zeros((self.nn, 2, self.A)); q = 1/(1+math.exp(eta))
        for h, ni in self.nodes.items():
            if len(h) == self.T - 1:
                th[ni,0,0] = math.log(1-q); th[ni,0,1] = math.log(q); th[ni,1,0] = math.log(q); th[ni,1,1] = math.log(1-q)
                if self.A > 2: th[ni,:,2:] = -12.0
        return th.reshape(-1)

def run(T, A, X, eps, n_random, seed, seeds_eta):
    Xa = [np.array(x) for x in X]
    Dmat = np.unique(np.array([x - xp for x in Xa for xp in Xa]), axis=0)
    pb = Problem(T, A, Dmat, eps); rng = np.random.default_rng(seed)
    starts = [pb.seed_lastonly(eps)] + [pb.seed_perstep(eta) for eta in seeds_eta]
    starts += [s + rng.normal(scale=0.3, size=pb.n) for s in list(starts) for _ in range(2)]
    starts += [rng.normal(scale=1.0, size=pb.n) for _ in range(n_random)]
    best = (0.0, 0.0)
    for th0 in starts:
        try:
            res = minimize(lambda th: -pb.stats(th)[0], th0, method="SLSQP",
                           constraints=[{"type": "ineq", "fun": lambda th: eps - pb.stats(th)[1]}],
                           options={"maxiter": 300, "ftol": 1e-12})
            th = res.x
        except Exception:
            continue
        chi2, G, en = pb.stats(th)
        if G.max() <= eps * (1 + 1e-6) and chi2 > best[0]: best = (chi2, en)
    return best

def X_one_plus_ones(T):
    X = [tuple([0]*T)] + [tuple(1 if j == i else 0 for j in range(T)) for i in range(T)] + [tuple([1]*T)]
    return X
def X_window(T, w):
    out = set()
    for i in range(0, T - w + 1):
        W = list(range(i, i + w))
        for bits in itertools.product([0,1], repeat=w):
            x = [0]*T
            for b, t in zip(bits, W): x[t] = b
            out.add(tuple(x))
    return sorted(out)

if __name__ == "__main__":
    eps = 1.0
    print("domain | T | A | best chi2 | energy=T^2 chi2 | sampling chi2 | predicted-mech chi2 | dyn. lemma energy bound")
    for T in [3, 4, 5]:
        X = X_one_plus_ones(T)
        A = 3 if T <= 4 else 2
        chi2, en = run(T, A, X, eps, n_random=12 if T <= 4 else 6, seed=T, seeds_eta=[eps/T, eps/2])
        cs = (math.exp(eps)-1)**2/(math.exp(eps)*T**2)
        print(f"X_1+{{1}} | {T} | {A} | {chi2:.5f} | {en:.4f} | {cs:.5f} | sampling | {math.exp(2*eps)*(math.exp(eps)-1)**2:.4f}", flush=True)
    for (T, w) in [(4, 2), (6, 2), (6, 3)]:
        X = X_window(T, w)
        A = 2
        # predicted: strided sampler with eta = eps/2 on ~T/w active times: chi2 ~ (1/T^2)*(T/w)*(e^{eta}-1)^2/e^{eta}
        chi2, en = run(T, A, X, eps, n_random=6, seed=10*T+w, seeds_eta=[eps/(2*w), eps/2])
        cs = (math.exp(eps)-1)**2/(math.exp(eps)*T**2)
        eta = eps/2; k = math.ceil(T/w)
        pred = k*(math.exp(eta)-1)**2/(math.exp(eta)*T**2)
        print(f"window w={w} | {T} | {A} | {chi2:.5f} | {en:.4f} | {cs:.5f} | strided {pred:.5f} | static bound {k*(math.exp(2*eps)-1)**2:.3f}", flush=True)
