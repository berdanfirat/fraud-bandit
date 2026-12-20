"""Bütçe kısıtlı seçim politikaları.

Hepsi aynı arayüzü kullanır:
    sel = policy.select(X, c, B, rng, y=None)   # y yalnızca Oracle'a verilir
    policy.update(X[sel], y[sel], c[sel])       # yalnızca seçilenlerin etiketi
    policy.end_day()

LinUCB ailesinde öğrenme hedefi iki şekilde kurulabilir:
    target="y"  (önerilen):  θ̂ fraud olasılığını öğrenir; skor = c · (x'θ̂ + α·√(x'A⁻¹x))
    target="cy" (raporun ilk hâli): θ̂ doğrudan r = c·y'yi öğrenir; skor = x'θ̂ + α·√(x'A⁻¹x)
Her iki durumda da gerçekleşen ödül r = c·y'dir; değişen yalnızca modelin öğrendiği hedeftir.
"""
from collections import deque

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular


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
    """Teorik üst sınır: o günün gerçek fraud'larından tutarı en yüksek B işlem."""
    name = "Oracle"
    needs_labels = True

    def select(self, X, c, B, rng, y=None):
        return _top_b(c * y, B, rng)


class LinUCB(Policy):
    """Paylaşımlı parametreli (Li vd. 2010, tek model) bütçe kısıtlı LinUCB.

    memory:
        None                -> standart LinUCB (A sürekli büyür)
        ("discount", γ)     -> Discounted LinUCB: A ← γA + ΣxxT + (1-γ)λI, b ← γb + Σrx
                               (Russac vd. 2019 ağırlıklı ridge yaklaşımının tek-matris
                               basitleştirmesi; γ gün başına uygulanır)
        ("window", W)       -> Sliding-Window LinUCB: yalnızca son W günün gözlemleri
    """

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
        # √(x'A⁻¹x) = ‖L⁻¹x‖  (A = LLᵀ), tüm işlemler için tek seferde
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
        else:  # sliding window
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
    """Doğrusal Thompson Örneklemesi (Agrawal ve Goyal 2013): her gün θ̃ ~ N(θ̂, v² A⁻¹) örneklenir,
    skor = c · x'θ̃ (günün tüm işlemleri için aynı θ̃). Belirsizlik primi yoktur."""

    def __init__(self, d, v=0.3, lam=1.0, name=None):
        super().__init__(d, alpha=0.0, lam=lam, target="y", memory=None, name=name or f"Thompson (v={v:g})")
        self.v = v

    def select(self, X, c, B, rng, y=None):
        z = rng.standard_normal(self.d)
        theta_t = self.theta + self.v * solve_triangular(self._chol[0].T, z, lower=False, check_finite=False)
        return _top_b(c * (X.astype(np.float64, copy=False) @ theta_t), B, rng)


class HybridTerminalLinUCB(LinUCB):
    """Terminal düzeyinde belirsizlik içeren hibrit LinUCB (Li vd. 2010'daki paylaşımlı + kola özel
    parametre fikrinin terminal sabit terimine uyarlanması).

    p̂ = x'θ̂ + β̂_u,  β̂_u = Σ_u (y − x'θ̂) / (n_u + λ_u)   (terminal u için ridge sabit terim)
    skor = c · ( x'θ̂ + β̂_u + α·√(x'A⁻¹x) + α_u / √(λ_u + n_u) )
    n_u ve toplamlar günlük ρ oranıyla üstel olarak eskitilir (saldırı süresi sınırlı).
    Yalnızca politikanın KENDİ incelediği işlemler terminal istatistiklerine girer.
    """

    def __init__(self, d, n_term, alpha=0.3, alpha_u=0.05, lam=1.0, lam_u=1.0, rho=0.97, name=None):
        super().__init__(d, alpha=alpha, lam=lam, target="y", memory=None,
                         name=name or f"Hibrit LinUCB (α={alpha:g}, α_u={alpha_u:g})")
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
        s = self.rho ** self.t                     # saklanan değerler ρ^{-t} ile ölçeklenmiştir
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


def make_policy(spec: dict, d: int, lam: float = 1.0, n_term: int = 0) -> Policy:
    """spec örnekleri:
        {"kind": "oracle"}, {"kind": "random"}, {"kind": "greedy"},
        {"kind": "egreedy", "epsilon": 0.1}, {"kind": "linucb", "alpha": 0.3},
        {"kind": "dlinucb", "alpha": 0.3, "gamma": 0.95},
        {"kind": "swlinucb", "alpha": 0.3, "window": 28}
    Ortak: "target": "y" | "cy"
    """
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
    raise ValueError(f"Bilinmeyen politika: {k}")
