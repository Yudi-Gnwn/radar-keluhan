"""Slice, tag kesalahan, dan grafik laporan. Semua dari prediksi out-of-fold data dev."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import ROOT
from evaluate import GRID, expected_cost, slice_table

H = ROOT / "hasil"
BIRU, ABU, MERAH = "#1f4e79", "#a6a6a6", "#c0504d"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "axes.titlesize": 10.5, "legend.frameon": False})
koma = lambda d: plt.FuncFormatter(lambda v, _: f"{v:.{d}f}".replace(".", ","))
persen = plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}%")

# Tag diberikan dengan membaca 100 kesalahan acak (hasil/error_sample.csv) satu per satu, lalu 11 tag dikoreksi pada 30 Desember 2026.
TAGS = {
    "isi campuran": "2231 2401 2413 2423 2448 2631 2636 2637 2640 2921 2922 2947 3009 3044 3048 3126 3519 3521 3526 3590 3625 3641 3865 4037 4131 4214 4228 4283 4729 4798 5063 5064 5092 5176 5183 5307 5328",
    "pujian memakai kata negatif": "520 549 617 619 1159 1212 1221 1520 1536 2497 2907 2954 2980 2982 3448 3517 3539 3546 3552 3572 3628 4150 4153 4261 4691 5292 5336",
    "pujian tanpa kata kunci jelas": "1123 1126 1220 1552 1955 2279 4315 4723 4774 5300 5345",
    "huruf dipanjangkan atau slang": "335 1329 1535 1826 1939 2244 2245 2305 2346 2387 3114 3115",
    "keluhan pendek atau halus": "467 856 874 1049 2090 2813 3767 4005",
    "label meragukan": "2441 3135 3558 4794 4820",
}


def main():
    dev, oof = pd.read_csv(ROOT / "data" / "dev.csv"), pd.read_csv(H / "oof.csv")
    decision = json.loads((H / "keputusan.json").read_text())
    utama = decision.get("model_utama") or (
        "kandidat" if decision.get("syarat_biaya_lolos") and decision.get("syarat_latency_lolos", True) else "stabil"
    )
    y, prob, thr = dev["y"].to_numpy(), oof[utama].to_numpy(), decision["threshold"][utama]

    sample = pd.read_csv(H / "error_sample.csv")
    lookup = {int(i): tag for tag, ids in TAGS.items() for i in ids.split()}
    sample["tag"] = sample["row_id"].map(lookup)
    assert sample["tag"].notna().all() and len(lookup) == 100
    sample.to_csv(H / "error_tags.csv", index=False)
    tags = pd.crosstab(sample["tag"], sample["jenis"]).assign(total=lambda d: d.sum(axis=1)).sort_values("total", ascending=False)
    print(tags)

    dev["panjang"] = pd.cut(dev["text"].str.split().str.len(), [0, 5, 10, 20, 999], labels=["1-5 kata", "6-10 kata", "11-20 kata", "lebih dari 20 kata"])
    dev["harga"] = pd.qcut(dev["price"], 4, labels=["25% termurah", "menengah bawah", "menengah atas", "25% termahal"])
    dev["bintang"] = "bintang " + dev["rating"].astype(str)
    slices = pd.concat([slice_table(dev, prob, thr, c).assign(dimensi=c) for c in ("panjang", "harga", "bintang", "category")])
    slices.to_csv(H / "slice.csv", index=False)
    print(slices.round(3).to_string())
    wrong = (prob >= thr) != y
    print("error keseluruhan", wrong.mean())

    lc = pd.read_csv(H / "learning_curve.csv").groupby("frac").agg(n=("n", "mean"), latih=("latih", "mean"), val=("validasi", "mean"), sd=("validasi", "std"))
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.1))
    ax[0].plot(lc.n, lc.latih, marker="o", ms=4, color=ABU); ax[0].plot(lc.n, lc.val, marker="o", ms=4, color=BIRU)
    ax[0].fill_between(lc.n, lc.val - lc.sd, lc.val + lc.sd, color=BIRU, alpha=.15, lw=0)
    ax[0].text(lc.n.iloc[-1], lc.latih.iloc[-1] - .012, "data latih", color="#6f6f6f", ha="right"); ax[0].text(lc.n.iloc[-1], lc.val.iloc[-1] - .022, "validasi", color=BIRU, ha="right")
    ax[0].set(title="Learning curve", xlabel="Jumlah ulasan latih", ylabel="F1", ylim=(.86, 1.005)); ax[0].set_yticks([.88, .92, .96, 1.0]); ax[0].yaxis.set_major_formatter(koma(2))
    for v, c in (("stabil", ABU), ("kandidat", BIRU)):
        p = oof[v].to_numpy(); b = np.minimum((p * 10).astype(int), 9)
        ax[1].plot([p[b == k].mean() for k in range(10)], [y[b == k].mean() for k in range(10)], marker="o", ms=4, color=c, label={"stabil": "penuh", "kandidat": "pruning"}[v])
    ax[1].plot([0, 1], [0, 1], color="black", lw=.8, ls="--"); ax[1].legend(loc="upper left")
    ax[1].set(title="Kalibrasi", xlabel="Peluang keluhan dari model", ylabel="Proporsi keluhan sebenarnya")
    ax[1].xaxis.set_major_formatter(koma(1)); ax[1].yaxis.set_major_formatter(koma(1))
    fig.tight_layout(); fig.savefig(H / "g_learning_kalibrasi.png", dpi=200)

    fig, a = plt.subplots(figsize=(6.2, 2.9))
    cost = np.array([expected_cost(y, prob, t) for t in GRID])
    a.plot(GRID, cost, color=BIRU); a.plot(thr, cost[GRID == thr], "o", color=MERAH, ms=7); a.axvline(.5, color="black", lw=.8, ls="--")
    a.annotate(f"terpilih {thr:.2f}".replace(".", ",") + f"\nbiaya {cost[GRID == thr][0]:.1f}".replace(".", ","), (thr, cost[GRID == thr][0]), xytext=(.2, 25), color=MERAH, arrowprops={"arrowstyle": "-", "color": MERAH})
    a.set(title="Biaya terhadap threshold (data dev, out-of-fold)", xlabel="Threshold peluang keluhan", ylabel="Biaya per 100 ulasan", ylim=(0, None)); a.xaxis.set_major_formatter(koma(1))
    fig.tight_layout(); fig.savefig(H / "g_biaya.png", dpi=200)

    s = pd.concat([slices[slices.dimensi == d] for d in ("panjang", "harga", "bintang")] + [slices[(slices.dimensi == "category")].nlargest(5, "error_rate")])
    s = s.iloc[::-1].reset_index(drop=True)
    names = {"category": "kategori: ", "harga": "harga: "}
    fig, a = plt.subplots(figsize=(7.4, 4.5))
    col = [MERAH if lo > wrong.mean() else BIRU for lo in s.ci_low]
    a.hlines(s.index, s.ci_low, s.ci_high, color=col, lw=2, alpha=.45); a.scatter(s.error_rate, s.index, color=col, s=26, zorder=3)
    a.axvline(wrong.mean(), color="black", lw=.8, ls="--"); a.text(wrong.mean() + .003, len(s) - .35, f"rata-rata {wrong.mean() * 100:.1f}%".replace(".", ","), fontsize=9)
    a.set_yticks(s.index, [f"{names.get(d, '')}{n} (n={k})" for d, n, k in zip(s.dimensi, s.slice, s.n)]); a.xaxis.set_major_formatter(persen)
    a.set(xlabel="Tingkat kesalahan dan selang 95%", ylim=(-.6, len(s) + .3)); a.tick_params(axis="y", length=0)
    fig.tight_layout(); fig.savefig(H / "g_slice.png", dpi=200)


if __name__ == "__main__":
    main()
