"""SLSQP search over adaptive tree devices with explicit per-leaf constraints; seeded with known mechanisms."""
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

def tops_sum(a, s):
    pos = np.sort(np.maximum(a, 0), axis=1)[:, ::-1][:, :s].sum(axis=1)
    neg = np.sort(np.maximum(-a, 0), axis=1)[:, ::-1][:, :s].sum(axis=1)
    return pos + neg

class Problem:
    def __init__(self, T, A, s, eps):
        self.T, self.A, self.s, self.eps = T, A, s, eps
        self.nodes, self.nn, self.node_idx, self.out_idx = build(T, A)
        self.n = self.nn * 2 * A
    def probs(self, theta):
        th = theta.reshape(self.nn, 2, self.A); th = th - th.max(axis=2, keepdims=True)
        e = np.exp(th); p = e / e.sum(axis=2, keepdims=True)
        return np.clip(p, 1e-9, 1.0)
    def stats(self, theta):
        P = self.probs(theta); logP = np.log(P)
        l0 = logP[self.node_idx, 0, self.out_idx]; l1 = logP[self.node_idx, 1, self.out_idx]
        a = l1 - l0; q0 = np.exp(l0.sum(axis=1)); L = np.exp(a).mean(axis=1)
        return float(np.sum(q0 * (L - 1) ** 2)), tops_sum(a, self.s), a, q0
    def chi2(self, th): return self.stats(th)[0]
    def cons(self, th): return self.eps - self.stats(th)[1]   # >= 0 per leaf
    def seed_perstep(self, eta):
        th = np.zeros((self.nn, 2, self.A))
        q = 1 / (1 + math.exp(eta))
        th[:, 0, 0] = math.log(1 - q); th[:, 0, 1] = math.log(q)
        th[:, 1, 0] = math.log(q);     th[:, 1, 1] = math.log(1 - q)
        if self.A > 2: th[:, :, 2:] = -12.0
        return th.reshape(-1)
    def seed_sampling(self):
        th = np.zeros((self.nn, 2, self.A))
        q = 1 / (1 + math.exp(self.eps))
        for h, ni in self.nodes.items():
            if len(h) == self.T - 1:
                th[ni, 0, 0] = math.log(1 - q); th[ni, 0, 1] = math.log(q)
                th[ni, 1, 0] = math.log(q);     th[ni, 1, 1] = math.log(1 - q)
                if self.A > 2: th[ni, :, 2:] = -12.0
        return th.reshape(-1)

def run(T, A, s, eps, n_random, seed):
    pb = Problem(T, A, s, eps); rng = np.random.default_rng(seed)
    starts = [pb.seed_sampling(), pb.seed_perstep(eps / min(2 * s, T))]
    starts += [pb.seed_perstep(eps / min(2 * s, T)) + rng.normal(scale=0.3, size=pb.n) for _ in range(3)]
    starts += [pb.seed_sampling() + rng.normal(scale=0.3, size=pb.n) for _ in range(3)]
    starts += [rng.normal(scale=1.0, size=pb.n) for _ in range(n_random)]
    best = 0.0; best_th = None
    for th0 in starts:
        try:
            res = minimize(lambda th: -pb.chi2(th), th0, method="SLSQP",
                           constraints=[{"type": "ineq", "fun": pb.cons}], options={"maxiter": 400, "ftol": 1e-12})
            th = res.x
        except Exception:
            continue
        c, G, a, q0 = pb.stats(th)
        if G.max() <= eps * (1 + 1e-6) and c > best: best, best_th = c, th
    return best, best_th, pb

def chi2_sampling(T, eps):  return (math.exp(eps) - 1) ** 2 / (math.exp(eps) * T ** 2)
def chi2_perstep(T, s, eps):
    eta = eps / min(2 * s, T);  return (math.exp(eta) - 1) ** 2 / (math.exp(eta) * T)
def pathwise_bound(T, s, eps): return ((math.exp(eps) - 1) ** 2 + T * (math.exp(eps / s) - 1) ** 2) / T ** 2

if __name__ == "__main__":
    eps = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    configs = [(2, 2, 30), (2, 3, 30), (3, 2, 30), (3, 3, 20), (4, 2, 20), (4, 3, 6), (5, 2, 10), (6, 2, 6)]
    print(f"eps={eps}   T s A | best chi2 | sampling | per-step | max(two) | pathwise UB | best/max(two)", flush=True)
    for (T, A, nr) in configs:
        for s in range(1, min(T, 3) + 1):
            t0 = time.time()
            best, th, pb = run(T, A, s, eps, nr, seed=100 * T + 10 * A + s)
            cs, cp = chi2_sampling(T, eps), chi2_perstep(T, s, eps)
            flag = "  <-- EXCEEDS" if best / max(cs, cp) > 1.02 else ""
            print(f"{T:2d} {s:2d} {A:2d} | {best:.6f} | {cs:.6f} | {cp:.6f} | {max(cs,cp):.6f} | {pathwise_bound(T,s,eps):.6f} | {best/max(cs,cp):.3f}{flag}   ({time.time()-t0:.0f}s)", flush=True)
            if flag:
                _, _, a, q0 = pb.stats(th)
                for li in np.argsort(-q0)[:6]: print("     q0=%.3f a=%s" % (q0[li], np.round(a[li], 3)), flush=True)
