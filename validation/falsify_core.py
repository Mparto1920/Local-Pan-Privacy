"""
Numerical falsification checks for the core lemmas of
"Privacy Domains and Information Capacity in Local Pan-Private Streaming".
These are proof-validation tools only; nothing here is used as a proof.

Checks:
  1. G_X(a) = sup_{x,x' in X} |<x-x',a>| for X_s equals top-s(+) + top-s(-).            [Lemma: sparse geometry]
  2. Exact X_s-parameter of per-step RR at level eta equals eta*min(2s,T).              [Prop: per-step RR]
  3. Pathwise energy bound for X_s:  sum_t (e^{a_t}-1)^2 <= (e^eps-1)^2 + T (e^{eps/s}-1)^2.  [Lemma: big/small]
  4. Window domain: G_{X^win_w}(a) = max_W sum_W a^+ + max_W sum_W a^-  (brute force).  [Lemma: window geometry]
  5. Strided mechanism: exact X^win_w-parameter is 2*eta; every window has exactly one active time.
  6. Weight-based domain X_1 ∪ {weight m} (2m<=T): pathwise bound
        sum_t D_t^2 <= 2 (e^{2eps}-1)^2 + T (e^{eps/m}-1)^2   on boundary points of the polar body.  [Lemma: top-m with fill]
  7. Master lower-bound constants: 4e(e-1)^2/49 < log 2 ; threshold g <= (e-1)/(7 e^{3/2}) ; 7.34*20.35 < 150.
  8. Window domain pathwise energy bound: sum_t (e^{a_t}-1)^2 <= ceil(T/w) (e^eps-1)^2 on the boundary of the polar body.
  9. Remark (static geometry loose above half weight): for W={0,1,T-1}, T even, the alternating vector (eps/2)(-1)^t
        satisfies G_{X_W}(a) <= eps (brute force) and has energy of order T eps^2.
 10. Sparse outradius: sup{||a||_2 : G_{X_s}(a) <= 1} is of order max(1, sqrt(T)/s) (random search lower bound + proof upper bound).
"""
import itertools, math
import numpy as np
rng = np.random.default_rng(2026)

def G_brute(a, X):
    X = [np.array(x) for x in X]
    return max(abs(np.dot(x - xp, a)) for x in X for xp in X)

def G_tops(a, s):
    pos = sorted([v for v in a if v > 0], reverse=True)[:s]
    neg = sorted([-v for v in a if v < 0], reverse=True)[:s]
    return sum(pos) + sum(neg)

def Xs(T, s): return [x for x in itertools.product([0,1], repeat=T) if sum(x) <= s]

def rand_a(T):
    a = rng.normal(size=T) * rng.choice([0.1, 1.0, 3.0])
    r = rng.random()
    if r < 0.25: a[rng.random(T) < 0.5] = 0.0
    elif r < 0.4: a = np.abs(a)
    elif r < 0.5: a = -np.abs(a)
    elif r < 0.6:
        k = int(rng.integers(1, T+1)); a[rng.permutation(T)[k:]] = 0.0
    if rng.random() < 0.2:  # ties
        a = np.round(a, 1)
    return a

# ---- 1 ----
worst = 0.0
for T in range(2, 7):
    for s in range(1, T+1):
        X = Xs(T, s)
        for _ in range(150):
            a = rand_a(T); worst = max(worst, abs(G_brute(a, X) - G_tops(a, s)))
print("[1] sparse-domain functional: max |brute - top-s| =", worst)

# ---- 2 ----
ok = True
for T in range(1, 8):
    for s in range(1, T+2):
        for eta in [0.1, 0.37, 1.0, 2.5]:
            m = max(G_tops(eta*np.array(sg), s) for sg in itertools.product([-1,1], repeat=T))
            ok &= abs(m - eta*min(2*s, T)) < 1e-12
print("[2] per-step RR exact X_s-parameter = eta*min(2s,T):", ok)

# ---- 3 ----
viol = 0; ratio = 0.0
for T in [2, 3, 5, 8, 12, 20]:
    for s in [1, 2, 3, 5, 8]:
        if s > T: continue
        for eps in [0.2, 1.0, 2.0]:
            for _ in range(2000):
                a = rand_a(T); g = G_tops(a, s)
                if g == 0: continue
                a = a * (eps / g)
                en = float(np.sum((np.exp(a)-1)**2)); bd = (math.exp(eps)-1)**2 + T*(math.exp(eps/s)-1)**2
                viol += en > bd + 1e-9; ratio = max(ratio, en/bd)
print("[3] sparse pathwise energy bound: violations =", viol, " max energy/bound =", round(ratio, 3))

# ---- 4 ----
def windows(T, w): return [set(range(i, min(i+w, T))) for i in range(0, T - w + 1)] if w <= T else [set(range(T))]
def Xwin(T, w):
    Ws = windows(T, w); out = set()
    for W in Ws:
        Wl = sorted(W)
        for bits in itertools.product([0,1], repeat=len(Wl)):
            x = [0]*T
            for b, t in zip(bits, Wl): x[t] = b
            out.add(tuple(x))
    return sorted(out)
def G_win(a, T, w):
    Ws = windows(T, w)
    return max(sum(max(a[t],0) for t in W) for W in Ws) + max(sum(max(-a[t],0) for t in W) for W in Ws)
worst = 0.0
for T in range(2, 7):
    for w in range(1, T+1):
        X = Xwin(T, w)
        for _ in range(120):
            a = rand_a(T); worst = max(worst, abs(G_brute(a, X) - G_win(a, T, w)))
print("[4] window-domain functional: max |brute - formula| =", worst)

# ---- 5 ----
ok = True
for T in range(2, 9):
    for w in range(1, T+1):
        for r in range(w):
            active = [t for t in range(T) if t % w == r]
            for W in windows(T, w):
                ok &= (len([t for t in active if t in W]) == 1)
        # exact parameter: max over sign patterns on active times of G_win
        for eta in [0.3, 1.0]:
            m = 0.0
            for r in range(w):
                active = [t for t in range(T) if t % w == r]
                for sg in itertools.product([-1,1], repeat=len(active)):
                    a = np.zeros(T)
                    for t, sgn in zip(active, sg): a[t] = sgn*eta
                    m = max(m, G_win(a, T, w))
            expected = 2*eta if (T >= 2*w or any(len([t for t in range(T) if t % w == r]) >= 2 for r in range(w))) else eta
            # with at least two active times of opposite sign one gets 2*eta; otherwise eta
            ok &= abs(m - expected) < 1e-12
print("[5] strided mechanism: one active time per window and exact parameter (2*eta when >=2 active times):", ok)

# ---- 6 ----
def Xweight(T, m):   # X_1 ∪ {weight exactly m}
    X = [tuple([0]*T)] + [tuple(1 if j==i else 0 for j in range(T)) for i in range(T)]
    X += [x for x in itertools.product([0,1], repeat=T) if sum(x) == m]
    return sorted(set(X))
viol = 0; ratio = 0.0; trials = 0
for T in [4, 5, 6, 7, 8]:
    for m in range(2, T//2 + 1):
        X = [np.array(x) for x in Xweight(T, m)]
        D = np.array([x - xp for x in X for xp in X])        # difference vectors
        for eps in [0.3, 1.0]:
            for _ in range(600):
                a = rand_a(T)
                g = float(np.max(np.abs(D @ a)))
                if g == 0: continue
                a = a * (eps / g); trials += 1
                en = float(np.sum((np.exp(a)-1)**2)); bd = 2*(math.exp(2*eps)-1)**2 + T*(math.exp(eps/m)-1)**2
                viol += en > bd + 1e-9; ratio = max(ratio, en/bd)
print("[6] weight-domain pathwise bound (2m<=T): trials =", trials, " violations =", viol, " max ratio =", round(ratio, 3))

# ---- 7 ----
e = math.e
print("[7] constants: 4e(e-1)^2/49 =", round(4*e*(e-1)**2/49, 4), "< log2 =", round(math.log(2), 4),
      "; g-threshold (e-1)/(7e^{3/2}) =", round((e-1)/(7*e**1.5), 4),
      "; (e-1)/sqrt(threshold) =", round((e-1)/math.sqrt((e-1)/(7*e**1.5)), 3),
      "; times 16cosh^2(1/2)=", round((e-1)/math.sqrt((e-1)/(7*e**1.5)) * 16*math.cosh(0.5)**2, 2), "< 150")

# ---- 8 ----
viol = 0; ratio = 0.0; trials = 0
for T in [2, 3, 4, 6, 8, 12]:
    for w in range(1, T+1):
        for eps in [0.3, 1.0, 2.0]:
            for _ in range(1500):
                a = rand_a(T); g = G_win(a, T, w)
                if g == 0: continue
                a = a * (eps / g); trials += 1
                en = float(np.sum((np.exp(a)-1)**2)); bd = math.ceil(T / w) * (math.exp(eps)-1)**2
                viol += en > bd + 1e-9; ratio = max(ratio, en/bd)
print("[8] window pathwise energy bound ceil(T/w)(e^eps-1)^2: trials =", trials, " violations =", viol, " max ratio =", round(ratio, 3))

# ---- 9 ----
ok = True
for T in [4, 6, 8]:
    eps = 1.0
    X = [tuple([0]*T)] + [tuple(1 if j==i else 0 for j in range(T)) for i in range(T)]
    X += [x for x in itertools.product([0,1], repeat=T) if sum(x) == T-1]
    a = np.array([(eps/2)*(-1)**t for t in range(1, T+1)])
    g = G_brute(a, X)
    en = float(np.sum((np.exp(a)-1)**2))
    ok &= g <= eps + 1e-12
    print(f"[9] W={{0,1,T-1}}, T={T}: G(alternating eps/2) = {g:.3f} <= eps ; energy = {en:.3f} (= T*(e^(1/2)-1)^2-ish, grows with T)")
print("[9] alternating vector admissible for all tested T:", ok)

# ---- 10 ----
for T in [4, 9, 16, 36]:
    for s in [1, 2, 3, 6]:
        if s > T: continue
        best = 0.0
        for _ in range(3000):
            a = rand_a(T); g = G_tops(a, s)
            if g == 0: continue
            best = max(best, float(np.linalg.norm(a / g)))
        # candidates: e_1 (norm 1) and (1/s)*ones (norm sqrt(T)/s)
        cand = max(1.0, math.sqrt(T)/s)
        ub = math.sqrt(4 + T/s**2)   # proof: ||a||^2 <= (sum_B |a|)^2 + T/s^2 <= 4 + T/s^2 ... (sum_B|a| <= 1 actually gives 1 + T/s^2)
        print(f"[10] T={T} s={s}: random-search outradius {best:.3f} ; candidate max(1,sqrt T/s) = {cand:.3f} ; proof upper bound sqrt(1+T/s^2) = {math.sqrt(1+T/s**2):.3f}")
