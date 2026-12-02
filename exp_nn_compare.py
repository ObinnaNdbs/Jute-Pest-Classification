"""Score the pixel neural networks (neural/pixel_mlp.py) next to the fixed Random Forest.

Both are scored on the fair split, every distinct photo once, out of fold. Photos are
resampled with the same 2,000 draws as exp_bootstrap.py, so the 95% intervals and the
differences are directly comparable with section 10 of final_results.md.

A network's score is the mean over its seeds (each draw also averages the seeds). The
"chosen" network for each image set is the size with the best validation macro-F1, which
uses training photos only, so the choice never looks at the scored photos.

Writes results/pixel_mlp_scores.csv, results/pixel_mlp_differences.csv and
figures/neural/nn_vs_forest.png.

Usage:
    python exp_nn_compare.py    # needs results/pixel_mlp_predictions.csv
"""

import numpy as np
import pandas as pd

from evaluation import INK, INK_2, SURFACE, plt
from exp_bootstrap import N_DRAWS, macro_f1, out_of_fold
from exp_matrix import OUT_DIR
from experiment_common import PROJECT_DIR, TRACKS

NN_SETS = ("full", "crop", "insect_black")
RF_SETS = ("full", "crop", "insect_only", "insect_black")
MAIN_RES = 64
SOURCES = ("native_256", "resized")
FIGURE_DIR = PROJECT_DIR / "figures" / "neural"
LABELS = {"full": "Full image", "crop": "Crop", "insect_only": "Insect only (masked histograms)",
          "insect_black": "Black background"}


def scores_of(runs, draws):
    """Point score, per-draw scores and per-source scores, each averaged over the seeds in runs."""
    points, boots, by_source = [], [], {s: [] for s in SOURCES}
    for d in runs:
        y, pred, src = d["y"].to_numpy(), d["pred"].to_numpy(), d["source"].to_numpy()
        points.append(macro_f1(y, pred))
        boots.append([macro_f1(y[i], pred[i]) for i in draws])
        for s in SOURCES:
            by_source[s].append(macro_f1(y[src == s], pred[src == s]) if (src == s).any() else np.nan)
    return float(np.mean(points)), np.mean(boots, axis=0), {s: float(np.mean(v)) for s, v in by_source.items()}, points


def main():
    preds = pd.read_csv(OUT_DIR / "pixel_mlp_predictions.csv", keep_default_na=False)
    runs_log = pd.read_csv(OUT_DIR / "pixel_mlp_runs.csv")
    source_of = preds.drop_duplicates("original").set_index("original")["source"]
    rng = np.random.default_rng(0)  # same draws as exp_bootstrap.py
    rows, diffs = [], []
    for track in TRACKS:
        forest = {images: out_of_fold(images, track)[0] for images in RF_SETS}
        order = forest["full"][["original"]]
        n = len(order)
        draws = [rng.integers(0, n, n) for _ in range(N_DRAWS)]
        boots, points = {}, {}

        for images in RF_SETS:
            d = forest[images].assign(source=forest[images]["original"].map(source_of))
            assert (d["original"].to_numpy() == order["original"].to_numpy()).all()
            point, boot, src, _ = scores_of([d], draws)
            boots["forest", images], points["forest", images] = boot, point
            rows.append({"classes": track, "model": "Random Forest (fixed)", "images": images, "res": None, "arch": None,
                         "macro_f1": point, "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                         "macro_f1_native_256": src["native_256"], "macro_f1_resized": src["resized"],
                         "seed_min": None, "seed_max": None, "val_macro_f1": None, "chosen": False, "n_photos": n})

        of_track = preds[preds["track"] == track]
        for (images, res, arch), group in of_track.groupby(["images", "res", "arch"]):
            runs = []
            for _, d in group.groupby("seed"):
                d = order.merge(d, on="original", how="left", validate="one_to_one")
                assert d["pred"].notna().all(), f"{track} {images} {res} {arch}: photos missing"
                runs.append(d.astype({"y": int, "pred": int}))
            point, boot, src, per_seed = scores_of(runs, draws)
            val = runs_log[(runs_log["track"] == track) & (runs_log["images"] == images) & (runs_log["res"] == res)
                           & (runs_log["arch"] == arch)]["val_macro_f1"].mean()
            boots["nn", images, res, arch], points["nn", images, res, arch] = boot, point
            rows.append({"classes": track, "model": "Neural network on pixels", "images": images, "res": res, "arch": arch,
                         "macro_f1": point, "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                         "macro_f1_native_256": src["native_256"], "macro_f1_resized": src["resized"],
                         "seed_min": min(per_seed), "seed_max": max(per_seed), "val_macro_f1": val, "chosen": False,
                         "n_photos": n})

        def add_diff(label, a, b):
            diff = boots[a] - boots[b]
            diffs.append({"classes": track, "compared": label, "difference": points[a] - points[b],
                          "ci_low": np.percentile(diff, 2.5), "ci_high": np.percentile(diff, 97.5)})

        chosen = {}
        for images in NN_SETS:
            candidates = [r for r in rows if r["classes"] == track and r["images"] == images and r["res"] == MAIN_RES]
            pick = max(candidates, key=lambda r: r["val_macro_f1"])
            pick["chosen"], chosen[images] = True, pick["arch"]
            add_diff(f"network ({pick['arch']}) minus forest, {images}", ("nn", images, MAIN_RES, pick["arch"]), ("forest", images))
            for one, two in (("1x32", "2x32"), ("1x64", "2x64"), ("1x32", "1x64"), ("2x32", "2x64")):
                add_diff(f"network {two} minus {one}, {images}", ("nn", images, MAIN_RES, two), ("nn", images, MAIN_RES, one))
        for a, b in (("crop", "full"), ("insect_black", "full"), ("insect_black", "crop")):
            add_diff(f"network: {a} minus {b}", ("nn", a, MAIN_RES, chosen[a]), ("nn", b, MAIN_RES, chosen[b]))

    table, diffs = pd.DataFrame(rows), pd.DataFrame(diffs)
    table.to_csv(OUT_DIR / "pixel_mlp_scores.csv", index=False)
    diffs.to_csv(OUT_DIR / "pixel_mlp_differences.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
    print(table.drop(columns=["n_photos"]).round(3).to_string(index=False))
    print(diffs.round(3).to_string(index=False))
    plot(table)


def plot(table):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, facecolor=SURFACE)
    colors = {"Random Forest": "#2a78d6", "1 layer": "#e3884a", "2 layers": "#8a5bc4"}
    for ax, track, title in zip(axes, TRACKS, ("17 classes", "12 native classes")):
        t = table[table["classes"] == track]
        x = np.arange(len(RF_SETS))
        for j, (label, pick) in enumerate((
                ("Random Forest", lambda im: t[(t["model"].str.startswith("Random")) & (t["images"] == im)]),
                ("1 layer", lambda im: best(t, im, ("1x32", "1x64"))),
                ("2 layers", lambda im: best(t, im, ("2x32", "2x64"))))):
            for i, im in enumerate(RF_SETS):
                r = pick(im)
                if r is None or r.empty:
                    continue
                r = r.iloc[0]
                xi = x[i] + (j - 1) * 0.26
                ax.bar(xi, r["macro_f1"], 0.24, color=colors[label], label=label if i == 0 else None)
                ax.errorbar(xi, r["macro_f1"], [[r["macro_f1"] - r["ci_low"]], [r["ci_high"] - r["macro_f1"]]],
                            color=INK, lw=1, capsize=2)
                ax.text(xi, r["ci_high"] + 0.01, f"{r['macro_f1']:.2f}", ha="center", fontsize=8, color=INK_2)
        ax.set_xticks(x, [LABELS[s].replace(" (", "\n(") for s in RF_SETS], fontsize=9, color=INK_2)
        ax.set_title(title, loc="left", color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK_2)
    axes[0].set_ylabel("Fair macro-F1 (95% range)", color=INK_2)
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Handcrafted features + Random Forest vs. a neural network on raw pixels (64x64), fair split",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "nn_vs_forest.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def best(t, images, archs):
    """The listed network size with the better validation score, at the main resolution."""
    r = t[(t["images"] == images) & (t["res"] == MAIN_RES) & (t["arch"].isin(archs))]
    return None if r.empty else r.loc[[r["val_macro_f1"].idxmax()]]


if __name__ == "__main__":
    main()
