
import argparse
import re
 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
 
 
def load(path, col):
    df = pd.read_csv(path)
    if col is None:
        num = [c for c in df.columns if c != "group" and pd.api.types.is_numeric_dtype(df[c])]
        pref = [c for c in num if re.search("kad|score", c, re.I)]
        col = (pref or num)[-1]
    print(f"{path}: columns {list(df.columns)} -> using '{col}'")
    df = df.rename(columns={col: "kad"})[["group", "kad"]]
 
    floor = df.loc[df["group"].str.startswith("floor"), "kad"]
    floor = float(floor.iloc[0]) if len(floor) else None
    g = df[~df["group"].str.startswith("floor")].copy()
    parts = g["group"].str.extract(r"^(?P<regime>[^_]+)_(?P<spec>.+)_cfg(?P<cfg>[\d.]+|ALL)$")
    g = pd.concat([g, parts], axis=1).dropna(subset=["cfg"])
    bars = g[g["cfg"] == "ALL"].copy()
    g = g[g["cfg"] != "ALL"].copy()
    g["cfg"] = g["cfg"].astype(float)
    return g, bars, floor
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="LABEL=path/to/kad_summary.csv")
    ap.add_argument("--col", default=None, help="name of the KAD column in the csv")
    ap.add_argument("--out", default="kad_plot.png")
    args = ap.parse_args()
 
    runs = [r.split("=", 1) for r in args.run]
    all_bars = {}
    loaded = [(label, *load(path, args.col)) for label, path in runs]
    specs = sorted({s for _, g, _, _ in loaded for s in g["spec"].unique()},
                   key=lambda s: (not s.startswith("POOL"), s))
    cmap = plt.get_cmap("tab10")
    color = {s: cmap(i % 10) for i, s in enumerate(specs)}
    fig, axes = plt.subplots(1, len(runs), figsize=(6 * len(runs), 4.5), sharey=True, squeeze=False)
    for ax, (label, g, bars, floor) in zip(axes[0], loaded):
        all_bars[label] = (bars, floor)
        for spec, d in g.groupby("spec"):
            d = d.sort_values("cfg")
            pooled = spec.startswith("POOL")
            ax.plot(d["cfg"], d["kad"], marker="o", lw=3 if pooled else 1.3,
                    alpha=1 if pooled else 0.8, color=color[spec],
                    label=spec.replace("POOL-", "pooled: "))
        if floor is not None:
            ax.axhline(floor, ls="--", c="k", lw=1.2, label="real vs real (floor)")
        ax.axhline(0, c="grey", lw=0.5)
        ax.set_title(label)
        ax.set_xlabel("guidance scale (cfg)")
        ax.grid(alpha=0.25)
        print(label, "\n", g.pivot_table(index="spec", columns="cfg", values="kad").round(4), "\n")
    axes[0][0].set_ylabel("KAD vs reference (lower = closer)")
    handles, labels = {}, []
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    axes[0][-1].legend(list(handles.values()), list(handles.keys()), fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(args.out, dpi=160)
    print("saved", args.out)
 
    if any(len(b) for b, _ in all_bars.values()):
        n_bars = max(len(b) for b, _ in all_bars.values())
        fig2, axes2 = plt.subplots(1, len(runs), figsize=(6 * len(runs), max(4.5, 0.3 * n_bars + 1.5)), sharex=True, squeeze=False)
        for ax, (label, (b, floor)) in zip(axes2[0], all_bars.items()):
            b = b.sort_values("kad")
            ax.barh(b["spec"].str.replace("POOL-", "pooled: "), b["kad"],
                    color=[color.get(s, "grey") for s in b["spec"]])
            if floor is not None:
                ax.axvline(floor, ls="--", c="k", lw=1.2, label="real vs real (floor)")
                ax.legend(fontsize=8)
            ax.set_title(f"{label}: KAD pooled over all cfgs")
            ax.set_xlabel("KAD vs reference (lower = closer)")
            ax.grid(alpha=0.25, axis="x")
            print(label, "pooled over cfg\n", b.set_index("spec")["kad"].round(4).to_string(), "\n")
        fig2.tight_layout()
        out2 = args.out.rsplit(".", 1)[0] + "_bars.png"
        fig2.savefig(out2, dpi=160)
        print("saved", out2)
 
 
if __name__ == "__main__":
    main()
