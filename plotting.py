"""Rapor için 300 DPI, Türkçe etiketli grafikler ve Markdown/CSV tablolar."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Sabit renk ataması (renk politikayı takip eder, sıralamayı değil)
KIND_COLOR = {
    "greedy": "#257de0", "egreedy": "#f47230", "linucb": "#008a17",
    "dlinucb": "#6a4ce2", "swlinucb": "#ec4647", "oracle": "#191919", "random": "#9c9c9c","logreg": "#00897b",
}
KIND_STYLE = {"oracle": "--", "random": ":"}
FS_COLOR = {"F0": "#257de0", "F1": "#f47230", "F2": "#6a4ce2"}
B_COLOR = {50: "#257de0", 100: "#f47230", 200: "#008a17"}
TEXT2 = "#666666"

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "legend.frameon": False, "lines.linewidth": 2.0,
})


def _tr(x, dec=0):
    s = f"{x:,.{dec}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def tr_formatter(dec=0):
    return mticker.FuncFormatter(lambda x, _: _tr(x, dec))


def pct_formatter(dec=0):
    return mticker.FuncFormatter(lambda x, _: "%" + _tr(100 * x, dec))


def _save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png")
    plt.close(fig)


def _mean_by_day(daily, col):
    g = daily.groupby("day")[col]
    return g.mean(), g.std().fillna(0)


def _main_selection(daily, B):
    """E1'den rapordaki ana politika kümesi."""
    keep = {
        "kind=oracle", "kind=random", "kind=greedy|target=y" if False else "kind=greedy",
        "epsilon=0.1|kind=egreedy", "alpha=0.3|kind=linucb",
        "alpha=0.3|gamma=0.95|kind=dlinucb", "alpha=0.3|kind=swlinucb|window=28", "kind=logreg|lam=1.0",
    }
    d = daily[(daily.exp == "E1") & (daily.B == B) & (daily.spec.isin(keep))]
    return d


def _shade_warmup(ax, warmup):
    ax.axvspan(0, warmup, color="#f2f2f2", zorder=0, lw=0)
    ax.text(warmup / 2, 0.02, "ısınma", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=8, color=TEXT2)


def plot_cumulative(daily, out, B=100, warmup=30):
    d = _main_selection(daily, B)
    for metric, ylabel, fname in [
        ("reward", "Kümülatif önlenen finansal kayıp (bin para birimi)", f"fig1_kumulatif_onlenen_kayip_B{B}"),
        ("regret", "Kümülatif pişmanlık (bin para birimi)", f"fig2_kumulatif_pismanlik_B{B}"),
    ]:
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        _shade_warmup(ax, warmup)
        ends = []
        for (pol, kind), g in d.groupby(["policy", "kind"], sort=False):
            if metric == "regret" and kind in ("oracle", "random"):  # Rastgele ölçeği ezer; tabloda var
                continue
            cum = g.assign(c=g.groupby("seed")[metric].cumsum())
            m, s = _mean_by_day(cum, "c")
            ax.plot(m.index, m / 1e3, color=KIND_COLOR[kind], ls=KIND_STYLE.get(kind, "-"), label=pol)
            if s.max() > 0:
                ax.fill_between(m.index, (m - s) / 1e3, (m + s) / 1e3, color=KIND_COLOR[kind], alpha=0.12, lw=0)
            ends.append((m.iloc[-1] / 1e3, pol))
        ax.set_xlabel("Gün")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{'Önlenen kayıp' if metric == 'reward' else 'Pişmanlık'} — günlük bütçe B = {B}", loc="left")
        ax.yaxis.set_major_formatter(tr_formatter())
        ax.set_xlim(0, d.day.max())
        ax.legend(loc="upper left", bbox_to_anchor=(0.17, 1.0), fontsize=8, ncol=1)
        _save(fig, out, fname)


def plot_precision(daily, out, B=100, warmup=30):
    d = _main_selection(daily, B)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _shade_warmup(ax, warmup)
    for (pol, kind), g in d.groupby(["policy", "kind"], sort=False):
        m, _ = _mean_by_day(g, "precision")
        ax.plot(m.index, m.rolling(7, min_periods=1).mean(), color=KIND_COLOR[kind],
                ls=KIND_STYLE.get(kind, "-"), label=pol, lw=1.8)
    ax.set_xlabel("Gün")
    ax.set_ylabel("Precision@B (7 günlük hareketli ortalama)")
    ax.set_title(f"Günlük isabet oranı — B = {B}", loc="left")
    ax.yaxis.set_major_formatter(pct_formatter())
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, d.day.max())
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    _save(fig, out, f"fig3_precision_at_B_B{B}")


def plot_alpha(summary, out):
    s = summary[summary.exp == "E2"].copy()
    s["alpha"] = s.spec.str.extract(r"alpha=([\d.]+)").astype(float).fillna(0.0)[0]
    alphas = sorted(s.alpha.unique())
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, tgt, title in zip(axes, ("y", "cy"),
                              ("Önerilen: model y'yi öğrenir, skor = c·UCB",
                               "İlk hâl: model r = c·y'yi öğrenir")):
        for B in sorted(s.B.unique()):
            g = s[(s.target == tgt) & (s.B == B)].sort_values("alpha")
            x = [alphas.index(a) for a in g.alpha]
            ax.errorbar(x, g.oracle_orani, yerr=g.oracle_orani_std, color=B_COLOR[B], marker="o", ms=5,
                        capsize=2, label=f"B = {B}")
        ax.set_xticks(range(len(alphas)), [_tr(a, 1) if 0 < a < 1 else _tr(a) for a in alphas])
        ax.set_xlabel("Keşif katsayısı α  (α = 0 → Greedy)")
        ax.set_title(title, loc="left", fontsize=10)
    axes[0].set_ylabel("Önlenen kayıp / Oracle")
    axes[0].yaxis.set_major_formatter(pct_formatter())
    axes[0].legend(fontsize=8)
    fig.suptitle("α duyarlılık analizi (F2 öznitelikleri, ısınma sonrası 153 gün)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    _save(fig, out, "fig4_alpha_duyarlilik")


def _e1_main_summary(summary):
    keep = ["kind=random", "kind=greedy", "kind=logreg|lam=1.0", "epsilon=0.1|kind=egreedy", "alpha=0.3|kind=linucb",
            "alpha=0.3|gamma=0.95|kind=dlinucb", "alpha=0.3|kind=swlinucb|window=28", "kind=oracle"]
    s = summary[(summary.exp == "E1") & summary.spec.isin(keep)].copy()
    s["_o"] = s.spec.map({k: i for i, k in enumerate(keep)})
    return s.sort_values(["_o", "B"])


def plot_budget(summary, out):
    s = _e1_main_summary(summary)
    s = s[s.kind != "oracle"]
    pols = list(dict.fromkeys(s.policy))
    Bs = sorted(s.B.unique())
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(Bs)
    for j, B in enumerate(Bs):
        g = s[s.B == B].set_index("policy").loc[pols]
        x = np.arange(len(pols)) + (j - (len(Bs) - 1) / 2) * w
        ax.bar(x, g.oracle_orani, width=w - 0.02, color=B_COLOR[B], label=f"B = {B}", yerr=g.oracle_orani_std,
               error_kw=dict(lw=0.8, capsize=2, ecolor=TEXT2))
    ax.set_xticks(range(len(pols)), pols, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Önlenen kayıp / Oracle")
    ax.yaxis.set_major_formatter(pct_formatter())
    ax.set_ylim(0, 1)
    ax.set_title("Bütçe duyarlılığı: Oracle'a göre başarı (F2)", loc="left")
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    _save(fig, out, "fig5_butce_duyarlilik")


def plot_scenarios(summary, out, B=100):
    s = _e1_main_summary(summary)
    s = s[s.B == B]
    pols = list(s.policy)
    kinds = list(s.kind)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), sharey=True)
    for ax, sc, title in zip(axes, (1, 2, 3), ("Senaryo 1: yüksek tutar", "Senaryo 2: ele geçirilmiş terminal",
                                                "Senaryo 3: sızdırılmış kart")):
        v = s[f"s{sc}_adet_yakalama"].to_numpy()
        ax.barh(range(len(pols)), v, color=[KIND_COLOR[k] for k in kinds], height=0.7)
        for i, val in enumerate(v):
            ax.text(val + 0.01, i, "%" + _tr(100 * val), va="center", fontsize=7, color="#191919")
        ax.set_yticks(range(len(pols)), pols, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.15)
        ax.xaxis.set_major_formatter(pct_formatter())
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="y", visible=False)
    axes[1].set_xlabel("Yakalanan fraud işlem oranı (adet)")
    fig.suptitle(f"Senaryo bazlı kırılım — B = {B}, F2", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    _save(fig, out, f"fig6_senaryo_kirilim_B{B}")


def plot_feature_ablation(summary, out):
    s = summary[(summary.exp == "E3") & (summary.kind != "oracle")]
    pols = list(dict.fromkeys(s.policy))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, col, title in zip(axes, ("oracle_orani", "s2_adet_yakalama"),
                              ("Toplam: önlenen kayıp / Oracle", "Senaryo 2 yakalama oranı (adet)")):
        w = 0.26
        for j, fs in enumerate(("F0", "F1", "F2")):
            g = s[s.feature_set == fs].set_index("policy").loc[pols]
            x = np.arange(len(pols)) + (j - 1) * w
            ax.bar(x, g[col], width=w - 0.02, color=FS_COLOR[fs], label=fs)
        ax.set_xticks(range(len(pols)), pols, rotation=20, ha="right", fontsize=8)
        ax.yaxis.set_major_formatter(pct_formatter())
        ax.set_ylim(0, 1)
        ax.set_title(title, loc="left", fontsize=10)
    h, _ = axes[0].get_legend_handles_labels()
    fig.suptitle("Öznitelik ablasyonu — B = 100", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(h, ["F0: statik + gecikmeli etiket", "F1: statik + yalnızca analist geri bildirimi (katı)",
                   "F2: hepsi"], loc="lower center", ncol=3, fontsize=8)
    _save(fig, out, "fig7_oznitelik_ablasyonu")


def plot_s2_daily(daily, out, warmup=30):
    d = daily[(daily.exp == "E3") & (daily.spec == "kind=greedy")]
    fig, ax = plt.subplots(figsize=(7.2, 4))
    _shade_warmup(ax, warmup)
    labels = {"F0": "F0: statik + gecikmeli", "F1": "F1: yalnızca kendi incelemeleri (katı)", "F2": "F2: hepsi"}
    for fs, g in d.groupby("feature_set"):
        agg = g.groupby("day")[["caught_cnt_s2", "total_cnt_s2"]].mean()
        r = agg.caught_cnt_s2.rolling(7, min_periods=1).sum() / agg.total_cnt_s2.rolling(7, min_periods=1).sum()
        ax.plot(r.index, r, color=FS_COLOR[fs], label=labels[fs])
    ax.set_xlabel("Gün")
    ax.set_ylabel("Senaryo 2 yakalama oranı (7 gün)")
    ax.yaxis.set_major_formatter(pct_formatter())
    ax.set_ylim(0, 1)
    ax.set_xlim(0, d.day.max())
    ax.set_title("Senaryo 2 körlüğü: Greedy, B = 100", loc="left")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.17, 1.0))
    _save(fig, out, "fig8_senaryo2_gunluk")


# ----------------------------------------------------------------- tablolar
def _fmt_table(df, pct_cols=(), money_cols=(), dec_cols=()):
    t = df.copy()
    for c in pct_cols:
        t[c] = t[c].map(lambda v: "%" + _tr(100 * v, 1))
    for c in money_cols:
        t[c] = t[c].map(lambda v: _tr(v))
    for c in dec_cols:
        t[c] = t[c].map(lambda v: _tr(v, 3))
    return t


def write_tables(summary, out, data_summary=None):
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "ozet_tum_kosular.csv", index=False)
    md = []
    if data_summary is not None:
        md += ["## Tablo 1. Veri özeti", "", data_summary.to_markdown(index=False), ""]

    s = _e1_main_summary(summary)
    cols = {"policy": "Politika", "B": "B", "onlenen_kayip": "Önlenen kayıp", "pismanlik": "Pişmanlık",
            "oracle_orani": "Oracle'a oran", "precision_at_B": "Precision@B",
            "s1_adet_yakalama": "S1", "s2_adet_yakalama": "S2", "s3_adet_yakalama": "S3"}
    t = s[list(cols)].rename(columns=cols)
    t = _fmt_table(t, pct_cols=["Oracle'a oran", "Precision@B", "S1", "S2", "S3"],
                   money_cols=["Önlenen kayıp", "Pişmanlık"])
    md += ["## Tablo 2. Politika karşılaştırması (F2, ısınma sonrası gün 30–182)", "",
           "S1/S2/S3: ilgili senaryodaki fraud işlemlerin yakalanan oranı (adet).", "",
           t.to_markdown(index=False), ""]
    s[list(cols) + [c + "_std" for c in ("onlenen_kayip", "oracle_orani", "precision_at_B")]].to_csv(
        out / "tablo_politika_karsilastirma.csv", index=False)

    e1 = summary[summary.exp == "E1"]
    t = e1[["policy", "B", "oracle_orani", "precision_at_B", "s2_adet_yakalama"]].sort_values(["B", "oracle_orani"],
                                                                                            ascending=[True, False])
    t = _fmt_table(t.rename(columns={"policy": "Politika", "oracle_orani": "Oracle'a oran",
                                     "precision_at_B": "Precision@B", "s2_adet_yakalama": "S2"}),
                   pct_cols=["Oracle'a oran", "Precision@B", "S2"])
    md += ["## Tablo 3. Tüm E1 politikaları (D-LinUCB / SW-LinUCB varyantları dahil)", "",
           t.to_markdown(index=False), ""]

    e2 = summary[summary.exp == "E2"].copy()
    e2["alpha"] = e2.spec.str.extract(r"alpha=([\d.]+)").astype(float).fillna(0.0)[0]
    piv = e2.pivot_table(index=["target", "alpha"], columns="B", values="oracle_orani")
    piv.index = [("y (önerilen)" if tg == "y" else "c·y (ilk hâl)", a) for tg, a in piv.index]
    piv = piv.applymap(lambda v: "%" + _tr(100 * v, 1))
    piv.index = [f"{a} — α={_tr(b, 1) if 0 < b < 1 else _tr(b)}" for a, b in piv.index]
    piv.index.name = "Hedef — α"
    piv.columns = [f"B={c}" for c in piv.columns]
    md += ["## Tablo 4. α duyarlılığı — önlenen kayıp / Oracle (F2)", "", piv.to_markdown(), ""]

    e3 = summary[summary.exp == "E3"]
    order = list(dict.fromkeys(e3[e3.kind != "oracle"].policy)) + ["Oracle"]
    p3 = e3.pivot_table(index="policy", columns="feature_set", values=["oracle_orani", "s2_adet_yakalama"])
    p3 = p3.loc[[o for o in order if o in p3.index]]
    p3.index.name = "Politika"
    p3 = p3.applymap(lambda v: "%" + _tr(100 * v, 1))
    p3.columns = [f"{'Oracle oranı' if m == 'oracle_orani' else 'S2 yakalama'} {fs}" for m, fs in p3.columns]
    md += ["## Tablo 5. Öznitelik ablasyonu (B = 100)", "",
           "F0: statik + gecikmeli etiket (δ=7) · F1: statik + yalnızca analist geri bildirimi · F2: hepsi", "",
           p3.to_markdown(), ""]
    (out / "tablolar.md").write_text("\n".join(md), encoding="utf-8")


def make_all(daily, summary, out, data_summary=None, warmup=30):
    out = Path(out)
    figs = out / "grafikler"
    for B in sorted(daily[daily.exp == "E1"].B.unique()):
        plot_cumulative(daily, figs, B, warmup)
        plot_precision(daily, figs, B, warmup)
        plot_scenarios(summary, figs, B)
    plot_alpha(summary, figs)
    plot_budget(summary, figs)
    plot_feature_ablation(summary, figs)
    plot_s2_daily(daily, figs, warmup)
    write_tables(summary, out, data_summary)
