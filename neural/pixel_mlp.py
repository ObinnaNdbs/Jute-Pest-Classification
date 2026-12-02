"""Comparison baseline: a small supervised neural network fed the raw pixels.

This is NOT part of the classical pipeline. The professor allowed it as a comparison only.
It answers: how does a plain neural network on pixels compare with handcrafted features +
Random Forest, on the same fair split?

Model: a fully connected network (multilayer perceptron). The image is downsized, flattened
into one long list of pixel values, standardized (mean/std from the training rows), then:
    1 hidden layer:  32 or 64 nodes, ReLU
    2 hidden layers: 32-32 or 64-64 nodes, ReLU
followed by one output per class. No convolutions, no pretrained weights.

Evaluation matches the Random Forest's fair 5-fold scoring (exp_matrix.rotate_folds):
  - hold out each fair fold in turn; train on every copy of the other folds' photos
  - score the held-out fold with one image per photo, so every photo is scored exactly once
  - 15% of the training photos (all their copies) are set aside to pick the stopping epoch
    by macro-F1; the held-out fold is never used for any choice
  - three seeds per setting, because small networks vary from run to run

Image sets: full (Jute_Pest_256), crop (Jute_Pest_Crop256) and insect_black (Jute_Pest_Black256).
Main resolution 64x64 (12,288 inputs); 32x32 and 128x128 are run as a check.

Writes results/pixel_mlp_predictions.csv (one row per photo per run) and
results/pixel_mlp_runs.csv (stopping epoch and validation score per fold).
Score them with exp_nn_compare.py in the modeling environment.

Usage (from the project root, in .venv-vision, uses the GPU):
    .venv-vision\\Scripts\\python neural\\pixel_mlp.py
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_DIR / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_SETS = {"full": "features", "crop": "features/crop", "insect_black": "features/insect_black"}
ARCHS = {"1x32": (32,), "1x64": (64,), "2x32": (32, 32), "2x64": (64, 64)}
MAIN_RES, CHECK_RES = 64, (32, 128)
CHECK_ARCHS = ("1x64", "2x64")
SEEDS = (0, 1, 2)
TRACKS = ("all", "native12")
NATIVE_MIN_TRAIN, NATIVE_MIN_TEST = 250, 15  # same rule as jute_data.native_classes
VAL_SHARE, BATCH, MAX_EPOCHS, PATIENCE = 0.15, 128, 150, 20
LR, WEIGHT_DECAY = 1e-3, 1e-4


def load_meta(images: str) -> pd.DataFrame:
    meta = pd.read_csv(PROJECT_DIR / IMAGE_SETS[images] / "meta.csv", keep_default_na=False)
    fair = pd.read_csv(PROJECT_DIR / "fair_split.csv", keep_default_na=False)
    meta = meta.merge(fair, on="original", how="left", validate="one_to_one")
    meta["fair_rep"] = meta["fair_rep"].astype(str) == "True"
    return meta[meta["fair_split"] != "dropped"].reset_index(drop=True)


def native_classes(meta: pd.DataFrame) -> list[str]:
    native = meta[meta["source"] == "native_256"]
    train = native[native["split"] == "train"]["class"].value_counts()
    test = native[native["split"] == "test"]["class"].value_counts()
    classes = sorted(meta["class"].unique())
    return [c for c in classes if train.get(c, 0) >= NATIVE_MIN_TRAIN and test.get(c, 0) >= NATIVE_MIN_TEST]


def read_pixels(paths, res: int) -> np.ndarray:
    def one(p):
        with Image.open(PROJECT_DIR / p) as img:
            return np.asarray(img.convert("RGB").resize((res, res), Image.LANCZOS), dtype=np.uint8)
    with ThreadPoolExecutor(16) as pool:
        return np.stack(list(pool.map(one, paths)))


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    """Macro-F1 over the classes present in y (as sklearn with labels=np.unique(y))."""
    scores = []
    for c in np.unique(y):
        tp = np.sum((pred == c) & (y == c))
        denom = np.sum(pred == c) + np.sum(y == c)
        scores.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(scores))


def make_model(n_in: int, hidden: tuple, n_out: int) -> nn.Module:
    layers, width = [nn.Flatten()], n_in
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU()]
        width = h
    layers.append(nn.Linear(width, n_out))
    return nn.Sequential(*layers)


@torch.no_grad()
def predict(model, X):
    model.eval()
    return torch.cat([model(X[i:i + 2048]).argmax(1) for i in range(0, len(X), 2048)]).cpu().numpy()


def train_one(X, y, family, rep, train, test, hidden, n_classes, seed):
    """Train with early stopping on a family-held-out slice of the training rows; predict the test rows."""
    rng = np.random.default_rng(seed)
    fams = np.unique(family[train])
    val_fams = rng.choice(fams, int(round(VAL_SHARE * len(fams))), replace=False)
    is_val = np.isin(family, val_fams)
    fit_rows, val_rows = train & ~is_val, train & is_val & rep

    torch.manual_seed(seed)
    rows_of = lambda mask: torch.as_tensor(np.flatnonzero(mask), device=DEVICE)
    Xf = X[rows_of(fit_rows)]
    mean, std = Xf.mean(0, keepdim=True), Xf.std(0, keepdim=True).clamp_min(1e-3)
    norm = lambda mask: (X[rows_of(mask)] - mean) / std
    X_fit, X_val, X_test = norm(fit_rows), norm(val_rows), norm(test)
    y_fit = torch.as_tensor(y[fit_rows], device=DEVICE)

    model = make_model(X.shape[1], hidden, n_classes).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss()
    best, best_epoch, best_state, waited = -1.0, 0, None, 0
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(X_fit), device=DEVICE, generator=gen)
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            opt.zero_grad(set_to_none=True)
            loss_fn(model(X_fit[idx]), y_fit[idx]).backward()
            opt.step()
        score = macro_f1(y[val_rows], predict(model, X_val))
        if score > best:
            best, best_epoch, waited = score, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return predict(model, X_test), best, best_epoch, int(fit_rows.sum())


def runs():
    """(resolution, arch names, seeds) to run: everything at 64x64, a smaller check at 32 and 128."""
    yield MAIN_RES, tuple(ARCHS), SEEDS
    for res in CHECK_RES:
        yield res, CHECK_ARCHS, SEEDS[:1]


def main():
    OUT_DIR.mkdir(exist_ok=True)
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'})", flush=True)
    reference = load_meta("full")
    kept12 = native_classes(reference)
    preds, logs = [], []
    for res, arch_names, seeds in runs():
        for images in IMAGE_SETS:
            meta = load_meta(images)
            assert (meta["original"] == reference["original"]).all()
            start = time.perf_counter()
            pixels = read_pixels(meta["processed"], res)
            print(f"{images} @ {res}px: read {len(meta)} images in {time.perf_counter() - start:.0f}s", flush=True)
            X_all = torch.as_tensor(pixels, device=DEVICE).reshape(len(meta), -1).float() / 255
            for track in TRACKS:
                if track == "all":
                    classes, keep = sorted(meta["class"].unique()), np.ones(len(meta), dtype=bool)
                else:
                    classes = kept12
                    keep = ((meta["source"] == "native_256") & meta["class"].isin(kept12)).to_numpy()
                m = meta[keep].reset_index(drop=True)
                X = X_all[torch.as_tensor(np.flatnonzero(keep), device=DEVICE)]
                y = m["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
                family, fold, rep = m["family"].to_numpy(), m["fair_fold"].to_numpy(), m["fair_rep"].to_numpy()
                for arch in arch_names:
                    for seed in seeds:
                        t0, scored = time.perf_counter(), []
                        for k in range(5):
                            train, test = fold != k, (fold == k) & rep
                            p, val_f1, epoch, n_fit = train_one(X, y, family, rep, train, test, ARCHS[arch],
                                                                len(classes), seed * 100 + k)
                            preds.append(pd.DataFrame({"track": track, "images": images, "res": res, "arch": arch,
                                                       "seed": seed, "original": m.loc[test, "original"].to_numpy(),
                                                       "source": m.loc[test, "source"].to_numpy(), "fold": k,
                                                       "y": y[test], "pred": p}))
                            scored.append((y[test], p))
                            logs.append({"track": track, "images": images, "res": res, "arch": arch, "seed": seed,
                                         "fold": k, "val_macro_f1": val_f1, "best_epoch": epoch, "n_fit": n_fit})
                        yt, yp = map(np.concatenate, zip(*scored))
                        print(f"  {track:8s} {images:12s} {res:3d}px {arch} seed {seed}: macro-F1 {macro_f1(yt, yp):.3f}"
                              f"  ({time.perf_counter() - t0:.0f}s)", flush=True)
            del X_all
            torch.cuda.empty_cache()
        pd.concat(preds, ignore_index=True).to_csv(OUT_DIR / "pixel_mlp_predictions.csv", index=False)
        pd.DataFrame(logs).to_csv(OUT_DIR / "pixel_mlp_runs.csv", index=False)
    print("Saved results/pixel_mlp_predictions.csv and results/pixel_mlp_runs.csv")


if __name__ == "__main__":
    main()
