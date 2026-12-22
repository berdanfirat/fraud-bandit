"""Bütçe kısıtlı seçim politikaları.

Hepsi aynı arayüzü kullanır:
    sel = policy.select(X, c, B, rng, y=None)   # y yalnızca Oracle'a verilir
    policy.update(X[sel], y[sel], c[sel])       # yalnızca seçilenlerin etiketi
    policy.end_day()
"""
from collections import deque

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit


def _top_b(score, B, rng):
    """En yüksek skorlu B işlem; eşitlikler rastgele kırılır (tekrarlanabilir rng ile)."""
    order = np.lexsort((rng.random(score.shape[0]), -score))
    return order[:B]


class Policy:
    name = "policy"
    needs_labels = False

    def select(self, X, c, B, rng, y=None):
        raise NotImplementedError

    def begin_day(self, t, term):
        """Gün başında çağrılır (gün indeksi ve işlemlerin terminal numaraları; etiket YOK)."""
        pass

    def update(self, Xs, ys, cs):
        pass

    def end_day(self):
        pass


class RandomPolicy(Policy):
    name = "Rastgele"

    def select(self, X, c, B, rng, y=None):
        return rng.choice(X.shape[0], size=min(B, X.shape[0]), replace=False)


class OraclePolicy(Policy):
    """Teorik üst sınır: o günün gerçek sahteciliklerinden tutarı en yüksek B işlem."""
    name = "Oracle"
    needs_labels = True

    def select(self, X, c, B, rng, y=None):
        return _top_b(c * y, B, rng)


class LinUCB(Policy):
    """Paylaşımlı parametreli (Li vd. 2010, tek model) bütçe kısıtlı LinUCB."""

    def __init__(self, d, alpha=1.0, lam=1.0, target="y", memory=None, name=None):
        self.d, self.alpha, self.lam, self.target, self.memory = d, alpha, lam, target, memory
        self.A = lam * np.eye(d)
        self.b = np.zeros(d)
        self._dA = np.zeros((d, d))
        self._db = np.zeros(d)
        if memory is not None and memory[0] == "window":
            self._hist = deque(maxlen=memory[1])
        self.name = name or self._default_name()
        self._refresh()

    def _default_name(self):
        if self.memory is None:
            return "Greedy" if self.alpha == 0 else f"LinUCB (α={self.alpha:g})"
        kind, p = self.memory
        if kind == "discount":
            return f"D-LinUCB (α={self.alpha:g}, γ={p:g})"
        return f"SW-LinUCB (α={self.alpha:g}, W={p})"

    def _refresh(self):
        self._chol = cho_factor(self.A, lower=True)
        self.theta = cho_solve(self._chol, self.b)

    def predict(self, X):
        X = X.astype(np.float64, copy=False)
        mean = X @ self.theta
        if self.alpha == 0:
            return mean, np.zeros_like(mean)
        V = solve_triangular(self._chol[0], X.T, lower=True, check_finite=False)
        width = np.sqrt(np.einsum("ij,ij->j", V, V))
        return mean, width

    def scores(self, X, c):
        mean, width = self.predict(X)
        ucb = mean + self.alpha * width
        return c * ucb if self.target == "y" else ucb

    def select(self, X, c, B, rng, y=None):
        return _top_b(self.scores(X, c), B, rng)

    def update(self, Xs, ys, cs):
        Xs = Xs.astype(np.float64, copy=False)
        r = ys.astype(np.float64) if self.target == "y" else cs * ys
        self._dA += Xs.T @ Xs
        self._db += Xs.T @ r

    def end_day(self):
        if self.memory is None:
            self.A += self._dA
            self.b += self._db
        elif self.memory[0] == "discount":
            g = self.memory[1]
            self.A = g * self.A + self._dA + (1 - g) * self.lam * np.eye(self.d)
            self.b = g * self.b + self._db
        else:
            self._hist.append((self._dA.copy(), self._db.copy()))
            self.A = self.lam * np.eye(self.d) + sum(h[0] for h in self._hist)
            self.b = sum(h[1] for h in self._hist)
        self._dA[:] = 0
        self._db[:] = 0
        self._refresh()


class EpsilonGreedy(LinUCB):
    """Bütçenin (1-ε) kısmı en yüksek tahminlere, ε kısmı kalanlardan rastgele işlemlere."""

    def __init__(self, d, epsilon=0.1, lam=1.0, target="y", name=None):
        super().__init__(d, alpha=0.0, lam=lam, target=target, memory=None,
                         name=name or f"ε-Greedy (ε={epsilon:g})")
        self.epsilon = epsilon

    def select(self, X, c, B, rng, y=None):
        n_exp = int(round(self.epsilon * B))
        top = _top_b(self.scores(X, c), B - n_exp, rng)
        if n_exp == 0:
            return top
        mask = np.ones(X.shape[0], dtype=bool)
        mask[top] = False
        explore = rng.choice(np.flatnonzero(mask), size=n_exp, replace=False)
        return np.concatenate([top, explore])


class LinTS(LinUCB):
    """Doğrusal Thompson Örneklemesi (Agrawal ve Goyal 2013)."""

    def __init__(self, d, v=0.3, lam=1.0, name=None):
        super().__init__(d, alpha=0.0, lam=lam, target="y", memory=None, name=name or f"Thompson (v={v:g})")
        self.v = v

    def select(self, X, c, B, rng, y=None):
        z = rng.standard_normal(self.d)
        theta_t = self.theta + self.v * solve_triangular(self._chol[0].T, z, lower=False, check_finite=False)
        return _top_b(c * (X.astype(np.float64, copy=False) @ theta_t), B, rng)


class HybridTerminalLinUCB(LinUCB):
    """Terminal düzeyinde belirsizlik içeren hibrit LinUCB."""

    def __init__(self, d, n_term, alpha=0.3, alpha_u=0.05, lam=1.0, lam_u=1.0, rho=0.97, name=None):
        super().__init__(d, alpha=alpha, lam=lam, target="y", memory=None,
                         name=name or f"Hibrit LinUCB (α={alpha:g}, αu={alpha_u:g})")
        self.alpha_u, self.lam_u, self.rho, self.n_term = alpha_u, lam_u, rho, n_term
        self.Sy = np.zeros(n_term)
        self.Sn = np.zeros(n_term)
        self.Sx = np.zeros((n_term, d))
        self.t, self._term, self._sel = 0, None, None

    def begin_day(self, t, term):
        self.t, self._term = t, term

    def select(self, X, c, B, rng, y=None):
        mean, width = self.predict(X)
        u = self._term
        s = self.rho ** self.t
        n_u = self.Sn[u] * s
        resid = (self.Sy[u] - np.einsum("ij,j->i", self.Sx[u], self.theta)) * s
        beta = resid / (n_u + self.lam_u)
        score = c * (mean + beta + self.alpha * width + self.alpha_u / np.sqrt(self.lam_u + n_u))
        self._sel = _top_b(score, B, rng)
        return self._sel

    def update(self, Xs, ys, cs):
        super().update(Xs, ys, cs)
        w = self.rho ** (-self.t)
        u = self._term[self._sel]
        np.add.at(self.Sy, u, ys.astype(np.float64) * w)
        np.add.at(self.Sn, u, w)
        np.add.at(self.Sx, u, Xs.astype(np.float64) * w)


class OnlineLogisticRegression(Policy):
    """Kısmi geri bildirim altında günlük güncellenen L2-düzenlileştirilmiş lojistik regresyon.

    Kalibre edilmiş olasılık tahmini p̂ = σ(x'w) ∈ (0, 1) üretir; sıralama skoru c · p̂'dir.
    Sıcak başlangıçlı L-BFGS-B ile her gün yalnızca o güne kadar incelenen işlemler üzerinde çözülür.
    """

    def __init__(self, d, lam=1.0, name=None):
        self.d = d
        self.lam = float(lam)
        self.w = np.zeros(d, dtype=np.float64)
        self._lam_vec = np.full(d, self.lam, dtype=np.float64)
        self._lam_vec[0] = 1e-4  # sabit terim (intercept) için sayısal kararlılık
        self._cap = 4096
        self._n = 0
        self._X = np.empty((self._cap, d), dtype=np.float64)
        self._y = np.empty(self._cap, dtype=np.float64)
        self.name = name or f"Lojistik Reg. (λ={self.lam:g})"

    def predict_proba(self, X):
        z = np.clip(X.astype(np.float64, copy=False) @ self.w, -35.0, 35.0)
        return expit(z)

    def select(self, X, c, B, rng, y=None):
        if self._n == 0:
            return _top_b(np.zeros(X.shape[0], dtype=np.float64), B, rng)
        return _top_b(c * self.predict_proba(X), B, rng)

    def update(self, Xs, ys, cs):
        m = Xs.shape[0]
        if self._n + m > self._cap:
            while self._n + m > self._cap:
                self._cap *= 2
            Xn = np.empty((self._cap, self.d), dtype=np.float64)
            yn = np.empty(self._cap, dtype=np.float64)
            Xn[:self._n] = self._X[:self._n]
            yn[:self._n] = self._y[:self._n]
            self._X, self._y = Xn, yn
        self._X[self._n:self._n + m] = Xs
        self._y[self._n:self._n + m] = ys
        self._n += m

    def end_day(self):
        if self._n == 0:
            return
        X = self._X[:self._n]
        y = self._y[:self._n]
        lam_v = self._lam_vec

        def obj_grad(w):
            z = np.clip(X @ w, -35.0, 35.0)
            loss = float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * np.dot(lam_v, w * w))
            p = expit(z)
            grad = X.T @ (p - y) + lam_v * w
            return loss, grad

        res = minimize(obj_grad, self.w, method="L-BFGS-B", jac=True, options={"maxiter": 60, "ftol": 1e-7})
        self.w = res.x


def make_policy(spec: dict, d: int, lam: float = 1.0, n_term: int = 0) -> Policy:
    k, tgt = spec["kind"], spec.get("target", "y")
    if k == "oracle":
        return OraclePolicy()
    if k == "random":
        return RandomPolicy()
    if k == "greedy":
        return LinUCB(d, alpha=0.0, lam=lam, target=tgt)
    if k == "egreedy":
        return EpsilonGreedy(d, epsilon=spec["epsilon"], lam=lam, target=tgt)
    if k == "linucb":
        return LinUCB(d, alpha=spec["alpha"], lam=lam, target=tgt)
    if k == "dlinucb":
        return LinUCB(d, alpha=spec["alpha"], lam=lam, target=tgt, memory=("discount", spec["gamma"]))
    if k == "swlinucb":
        return LinUCB(d, alpha=spec["alpha"], lam=lam, target=tgt, memory=("window", spec["window"]))
    if k == "ts":
        return LinTS(d, v=spec["v"], lam=lam)
    if k == "hybrid":
        return HybridTerminalLinUCB(d, n_term, alpha=spec.get("alpha", 0.3), alpha_u=spec["alpha_u"], lam=lam)
    if k == "logreg":
        return OnlineLogisticRegression(d, lam=spec.get("lam", lam))
    raise ValueError(f"Bilinmeyen politika: {k}")
