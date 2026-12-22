import json, os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("FRAUD_OUT", ROOT / "results_final"))
BUDGETS = (50, 100, 200)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": .25,
    "font.size": 9,
    "figure.dpi": 150
})

G = OUT / "grafikler"
G.mkdir(parents=True, exist_ok=True)

a1 = json.load(open(OUT / "analiz1.json", encoding="utf-8"))
a2 = json.load(open(OUT / "analiz2.json", encoding="utf-8"))
sel = json.load(open(OUT / "selected.json", encoding="utf-8"))

COL = {
    "greedy": "#2478de",
    "egreedy": "#f47a2e",
    "linucb": "#008a1a",
    "dlinucb": "#6b4de0",
    "swlinucb": "#e84545",
    "ts": "#8c564b",
    "hybrid": "#d4a017",
    "oracle": "#111",
    "random": "#999",
    "logreg": "#00897b",
}

FAM_LABEL = {
    "greedy": "Greedy",
    "egreedy": "ε-Greedy",
    "linucb": "LinUCB",
    "dlinucb": "D-LinUCB",
    "swlinucb": "SW-LinUCB",
    "ts": "Thompson",
    "hybrid": "Hibrit LinUCB",
    "logreg": "Lojistik Reg.",
}


def _tr_num(x, dec=None):
    x = 0.0 if abs(x) < 1e-12 else x
    s = f"{round(x, 6):g}" if dec is None else f"{x:.{dec}f}"
    return s.replace(".", ",")


tr_fmt = mticker.FuncFormatter(lambda x, _: _tr_num(x))


# --- Şekil 5.10: bağımsız veri kümelerinde başarı
fig, ax = plt.subplots(1, 3, figsize=(10, 3.6), sharey=False)

for a, B in zip(ax, BUDGETS):
    rows = [
        g for g in a1["gen"]
        if g["B"] == B and g["fam"] not in ("random", "oracle")
    ]

    for i, g in enumerate(rows[::-1]):
        a.errorbar(
            100 * g["mean"], i,
            xerr=100 * g["std"],
            fmt="o",
            color=COL[g["fam"]],
            capsize=3
        )

        for v in g["per_ds"]:
            a.plot(
                100 * v, i, ".",
                color=COL[g["fam"]],
                alpha=.35,
                ms=4
            )

    a.set_yticks(range(len(rows)))
    a.set_yticklabels(
        [FAM_LABEL[g["fam"]] for g in rows[::-1]]
        if B == 50 else [],
        fontsize=8
    )

    a.xaxis.set_major_formatter(tr_fmt)
    a.set_title(f"B = {B}")
    a.set_xlabel("Oracle'a oranla önlenen kayıp (%)")

plt.tight_layout()
plt.savefig(G / "fig_genelleme.png", dpi=300)
plt.close()


# --- Şekil 5.11: Greedy'ye göre eşleştirilmiş fark (orman grafiği)
fig, ax = plt.subplots(1, 3, figsize=(10, 3.4), sharex=False)

for a, B in zip(ax, BUDGETS):
    rows = [
        p for p in a1["paired"]
        if p["B"] == B
    ][::-1]

    for i, p in enumerate(rows):
        a.errorbar(
            p["diff"], i,
            xerr=[
                [p["diff"] - p["ci"][0]],
                [p["ci"][1] - p["diff"]]
            ],
            fmt="o",
            color=COL[p["fam"]],
            capsize=3
        )

    a.axvline(0, color="k", lw=.8)
    a.set_yticks(range(len(rows)))
    a.set_yticklabels(
        [FAM_LABEL[p["fam"]] for p in rows]
        if B == 50 else [],
        fontsize=8
    )

    a.xaxis.set_major_formatter(tr_fmt)
    a.set_title(f"B = {B}")
    a.set_xlabel("Greedy'ye göre fark (yüzde puan, %95 GA)")

plt.tight_layout()
plt.savefig(G / "fig_eslestirilmis_fark.png", dpi=300)
plt.close()


# --- Şekil 5.13: doğrulama gecikmesi ve Senaryo 2 tavanı
sens = pd.DataFrame(a2["sens"])
s0 = sens[sens.fs == "F0"]

lin_alpha = _tr_num(sel["linucb|F2|100"]["spec"]["alpha"])

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))

for rate, mk in ((1.0, "o"), (0.8, "s"), (0.5, "^")):
    g = s0[s0.rate == rate]

    ax[0].plot(
        g.delay,
        100 * g.s2_greedy,
        marker=mk,
        color="#2478de",
        label=f"gözlenen (bildirim %{int(rate*100)})",
        alpha=.5 + .5 * rate
    )

    ax[0].plot(
        g.delay,
        100 * g.ceiling,
        marker=mk,
        ls="--",
        color="#e84545",
        label=f"tavan (H−τ)/H (bildirim %{int(rate*100)})",
        alpha=.5 + .5 * rate
    )

ax[0].set_xticks([3, 7, 14])
ax[0].yaxis.set_major_formatter(tr_fmt)
ax[0].set_xlabel("Doğrulama gecikmesi δ (gün)")
ax[0].set_ylabel("Senaryo 2 yakalama oranı (%)")
ax[0].legend(fontsize=6.5)
ax[0].set_title("Greedy, F0, B = 100")

for fs, mk in (("F0", "o"), ("F2", "s")):
    g = sens[(sens.fs == fs) & (sens.rate == 1.0)]

    ax[1].plot(
        g.delay,
        100 * g.greedy,
        marker=mk,
        color="#2478de",
        label=f"Greedy {fs}"
    )

    ax[1].plot(
        g.delay,
        100 * g.linucb,
        marker=mk,
        ls="--",
        color="#008a1a",
        label=f"LinUCB (α={lin_alpha}) {fs}"
    )

ax[1].set_xticks([3, 7, 14])
ax[1].yaxis.set_major_formatter(tr_fmt)
ax[1].set_xlabel("Doğrulama gecikmesi δ (gün)")
ax[1].set_ylabel("Oracle oranı (%)")
ax[1].legend(fontsize=7)
ax[1].set_title("Toplam başarı (B = 100)")

plt.tight_layout()
plt.savefig(G / "fig_gecikme_duyarliligi.png", dpi=300)
plt.close()


# --- Şekil 5.12: F1 modunda hibrit — Oracle oranı ve Senaryo 2 yakalama
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))

f1 = pd.DataFrame(a1["f1"])
f1 = f1[f1.label != "Oracle"]

names = [
    "Greedy",
    "LinUCB (α=0,3)",
    "Hibrit LinUCB"
]

for j, (col, ttl) in enumerate((
    ("mean", "Oracle oranı (%)"),
    ("s2", "Senaryo 2 yakalama oranı (%)")
)):
    for k, nm in enumerate(names):
        vals = [
            100 * f1[
                (f1.B == B) &
                (
                    f1.label.str.startswith(
                        nm.split(" (")[0]
                        if nm != "LinUCB (α=0,3)"
                        else "LinUCB"
                    )
                )
            ][col].iloc[0]
            for B in BUDGETS
        ]

        ax[j].bar(
            np.arange(3) + (k - 1) * .26,
            vals,
            .26,
            label=nm,
            color=["#2478de", "#008a1a", "#d4a017"][k]
        )

    ax[j].set_xticks(range(3))
    ax[j].set_xticklabels([f"B = {B}" for B in BUDGETS])
    ax[j].set_ylabel(ttl)
    ax[j].yaxis.set_major_formatter(tr_fmt)

# Dinamik veri kümesi sayısı
n_ds = a1.get("n_ds", len(a1["gen"][0]["per_ds"]))

ax[0].set_ylim(60, 85)
ax[0].legend(fontsize=7)
ax[0].set_title(
    f"Katı kısmi geri bildirim (F1), {n_ds} veri kümesi"
)
ax[1].set_title("Senaryo 2")

plt.tight_layout()
plt.savefig(G / "fig_hibrit_f1.png", dpi=300)
plt.close()


# --- Şekil 5.7: tespit gecikmesi dağılımı
# Yalnızca runs/ ve simdata/ mevcutsa yeniden üretilir.

runs_dir = OUT / "runs"

if runs_dir.exists() and any(runs_dir.glob("*.pkl")):
    import simulator as S
    import features as Fm
    import config as C

    from analysis_final import runs
    from analysis_final2 import data, episodes

    d0 = data(0)
    df, ep = episodes(d0)

    def delays(run):
        sel_mask = np.zeros(len(d0.y), dtype=bool)

        for s in run["selections"]:
            sel_mask[s] = True

        first = (
            df[sel_mask[df.i.values]]
            .groupby("ep").day.min()
        )

        e = ep.join(first.rename("first"))

        return (
            (e["first"] - e["start"]).dropna().values,
            e["first"].notna().mean()
        )

    R_ = {
        fs: [
            r for r in runs
            if r["meta"]["stage"] == "sens"
            and r["meta"]["delay"] == 7
            and r["meta"]["rate"] == 1.0
            and r["meta"]["fs"] == fs
            and r["meta"]["spec"]["kind"] == "greedy"
            and r["selections"] is not None
        ][0]
        for fs in ("F0", "F2")
    }

    # Güncellenmiş causal warmup parametresi
    sf = Fm.build_static_features(
        d0,
        C.WINDOWS,
        7,
        30,
        causal_warmup=C.CAUSAL_WARMUP
    )

    dfF1 = S.run(
        d0,
        sf,
        {"kind": "greedy"},
        "F1",
        100,
        seed=42,
        record_selection=True
    )

    R_["F1"] = dict(
        selections=dfF1.attrs["selections"]
    )

    plt.figure(figsize=(6.5, 3.4))

    for fs, c, lb in (
        ("F0", "#2478de", "F0"),
        ("F2", "#6b4de0", "F2"),
        ("F1", "#f47a2e", "F1 (katı)")
    ):
        dl, rt = delays(R_[fs])

        h, b = np.histogram(
            dl,
            bins=np.arange(0, 28, 1)
        )

        plt.step(
            b[:-1],
            100 * h / len(ep),
            where="post",
            color=c,
            label=(
                f"{lb} "
                f"(tespit edilen bölüm %{_tr_num(100*rt, 1)})"
            )
        )

    plt.axvline(8, color="k", ls="--", lw=.8)

    plt.text(
        8.3,
        plt.ylim()[1] * .85,
        "δ + 1 = 8 gün",
        fontsize=7
    )

    plt.xlabel(
        "Saldırının başlangıcından ilk yakalanan işleme kadar geçen gün"
    )
    plt.ylabel("Saldırı bölümü payı (%)")
    plt.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(G / "fig_tespit_gecikmesi.png", dpi=300)
    plt.close()

    json.dump(
        dict(n_ep=int(len(ep))),
        open(OUT / "ep_n.json", "w")
    )

else:
    print(
        "Not: results_final/runs/*.pkl bulunmadığından "
        "mevcut fig_tespit_gecikmesi.png korundu."
    )


# --- Şekil 4.1: öznitelik blokları zaman pencereleri (şematik)

fig, ax = plt.subplots(figsize=(8, 2.8))
ax.axis("off")

t, dl, n = 0, 3, 5


def bar(y, x0, x1, c, txt):
    ax.barh(
        y,
        x1 - x0,
        left=x0,
        color=c,
        height=.5
    )

    ax.text(
        (x0 + x1) / 2,
        y,
        txt,
        ha="center",
        va="center",
        color="w",
        fontsize=8
    )


bar(2, -(dl + n), -dl, "#2478de", "tüm etiketler")
bar(2, -dl, 0, "#ddd", "")

ax.text(
    -dl / 2,
    2,
    "henüz yok",
    ha="center",
    va="center",
    fontsize=8,
    color="#666"
)

bar(1, -n, 0, "#f47a2e", "incelenen işlemler")
bar(
    0,
    -(dl + n) - 3,
    -.2,
    "#239b3a",
    "etiketsiz öznitelikler (RFM, tutar, hacim)"
)

ax.barh(0, .2, left=-.2, color="#111", height=.5)

for y, s in (
    (2, "Gecikmeli etiketler D"),
    (1, "Analist geri bildirimi F"),
    (0, "Statik")
):
    ax.text(
        -(dl + n) - 3.4,
        y,
        s,
        ha="right",
        va="center",
        fontsize=8
    )

for x, s in (
    (-(dl + n), "t−δ−n"),
    (-n, "t−n"),
    (-dl, "t−δ"),
    (0, "t")
):
    ax.plot([x, x], [-.7, -.55], "k", lw=1)
    ax.text(x, -1.0, s, ha="center", fontsize=8)

ax.annotate(
    "",
    xy=(1.5, -.6),
    xytext=(-(dl + n) - 3, -.6),
    arrowprops=dict(arrowstyle="->")
)

ax.text(1.6, -.6, "gün", va="center", fontsize=8)

ax.text(
    .5,
    .0,
    "karar günü:\netiketler gizli",
    fontsize=7,
    va="center"
)

ax.set_xlim(-18, 6)
ax.set_ylim(-1.4, 2.6)

plt.savefig(
    G / "fig_zaman_pencereleri.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("figürler tamam")