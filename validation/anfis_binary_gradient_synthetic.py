import sys

import numpy as np


def gbell(x, a, b, c):
    return 1.0 / (1.0 + np.abs((x - c) / a) ** (2 * b))


def trap(x, a, b, c, d):
    up = np.where(b > a, (x - a) / (b - a + 1e-300), 1.0)
    down = np.where(d > c, (d - x) / (d - c + 1e-300), 1.0)
    return np.clip(np.minimum(up, down), 0.0, 1.0)


def firing(x1, x2, cont, binp, bintype):
    m1 = [gbell(x1, *p) for p in cont]
    m2 = [trap(x2, *p) if bintype == "trap" else gbell(x2, *p) for p in binp]
    W = np.stack([a * b for a in m1 for b in m2], 1)
    return W / W.sum(1, keepdims=True)


def loss(x1, x2, y, cont, binp, bintype):
    Wn = firing(x1, x2, cont, binp, bintype)
    theta, *_ = np.linalg.lstsq(Wn, y, rcond=None)
    return np.mean((Wn @ theta - y) ** 2)


def num_grad(f, P, h=1e-6):
    g = np.zeros_like(P)
    for idx in np.ndindex(P.shape):
        Pp, Pm = P.copy(), P.copy()
        Pp[idx] += h
        Pm[idx] -= h
        g[idx] = (f(Pp) - f(Pm)) / (2 * h)
    return g


def run(bintype, binp, x1, x2, y, cont, epochs=200, lr=0.5):
    binp = np.array(binp, float)
    cont = np.array(cont, float)
    start = binp.copy()
    gmax = 0.0
    for _ in range(epochs):
        gb = num_grad(lambda P: loss(x1, x2, y, cont, P, bintype), binp)
        gc = num_grad(lambda P: loss(x1, x2, y, P, binp, bintype), cont)
        gmax = max(gmax, np.abs(gb).max())
        binp -= lr * gb
        cont -= lr * gc
    Wn = firing(np.zeros(1) + 0.5, np.array([0.0, 1.0]), cont, binp, bintype)
    m = [trap(np.array([0.0, 1.0]), *p) if bintype == "trap" else gbell(np.array([0.0, 1.0]), *p) for p in binp]
    return start, binp, gmax, np.array(m)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 200
    x1 = rng.uniform(0, 1, n)
    x2 = rng.binomial(1, 0.4, n).astype(float)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(-1 + 2 * x1 + 1.5 * x2)))).astype(float)
    cont = [[0.5, 2, 0.0], [0.5, 2, 1.0]]
    designs = {
        "zero-gradient trapmf  No=[-1 -0.5 0.4 0.6]  Yes=[0.4 0.6 1.5 2]":
            ("trap", [[-1, -0.5, 0.4, 0.6], [0.4, 0.6, 1.5, 2.0]]),
        "default-style gbellmf No=[0.5 2 0]  Yes=[0.5 2 1]":
            ("bell", [[0.5, 2, 0.0], [0.5, 2, 1.0]]),
    }
    ok = True
    print("Synthetic Sugeno/ANFIS-like model: 1 continuous input (2 gbell MFs) + 1 binary input (2 MFs),")
    print("4 rules, constant consequents by least squares (hybrid-style), MF params by gradient descent,")
    print("200 epochs, central finite-difference gradients. Python re-implementation, NOT MATLAB.\n")
    for name, (t, p) in designs.items():
        s, e, gmax, m = run(t, p, x1, x2, y, cont)
        print(name)
        print(f"  max |dLoss/dparam| (binary MFs) over training: {gmax:.2e}")
        print(f"  max |param change| (binary MFs): {np.abs(e - s).max():.2e}")
        print(f"  memberships after training  mu_No(0),mu_No(1) = {m[0].round(4)}  mu_Yes(0),mu_Yes(1) = {m[1].round(4)}")
        if t == "trap":
            ok &= gmax == 0.0 and np.abs(e - s).max() == 0.0 and np.allclose(m, [[1, 0], [0, 1]])
        print()
    print(f"zero-gradient design keeps binary MFs fixed and crisp: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)
