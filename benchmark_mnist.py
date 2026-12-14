#!/usr/bin/env python3
"""
compute_table3.py — reproduce Table III (image classification, MNIST) and the
Fig. 1 correlation matrix of "A General Framework for Quantifying Stability and
Robustness of Machine Learning Explanations".

Outputs (in --out-dir):
  table3.csv             8 explainers x 13 metrics (full precision)
  table3_rounded.csv     same, rounded to 2 decimals (Table III formatting)
  fig1_correlations.csv  13x13 Pearson correlation matrix (Fig. 1)
  fig1_heatmap.png       annotated heatmap of the same matrix
  check_report.txt       deltas vs. the published values (--check)

Pipeline per explainer in {Grad, IG, GBP, SHAP, Grad-SG, IG-SG, GBP-SG, Square}:
  1. E(x) for N=1000 MNIST test images (Table II)               [cached]
  2. Inf / MS via evaluate_infid_sen (pert='Gaussian')
  3. fStab: cluster-count grid k in [K_MIN, K_MAX], partitions of X and E
     compared by CVI and aggregated over k
       - PCA/UMAP x {K-Means, Agglomerative}: clustering in embedding space
       - MSE / Cos / SSIM: agglomerative clustering on precomputed pixel distances
  4. fRobu: prediction-preserving Gaussian perturbations x' (argmax f(x') kept),
     fRobu = 1 - mean(normalized d(E(x), E(x'))), distances MSE/Cos/SSIM/UMAP

Run stages independently, e.g.:  python compute_table3.py --explainers Grad Square --check
SHAP is by far the slowest (KernelSHAP on 784 features); run it last.
"""
from __future__ import annotations

import itertools
import os
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import sklearn.cluster
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             pairwise_distances, v_measure_score)
from tqdm import tqdm
import umap

from saliency_evaluation import config, loader
from saliency_evaluation.eval_infid_sen import Args
from saliency_evaluation.infid_sen_utils import evaluate_infid_sen, get_explanation_pdt
from util import ssim  # custom SSIM for flat 28*28 vectors, data_range=1

# =============================================================================
# Configuration
# =============================================================================

redo = False
seed = 0
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
torch.set_default_dtype(torch.float32)
binary_I = False

device = "cuda" if torch.cuda.is_available() else "cpu"
print(torch.version.cuda)

N = 1000             # image classification, N=1000
batch_size = 256

# Inf / MS
pert = "Gaussian"         # perturbation type

# Stab
k_min = 2                 # cluster-count grid [k_min, k_max]
k_max= 10                 # = number of MNIST classes (as in training script)
linkage = "average"       # TODO: R3 sensitivity uses average/complete;

pca_components = 50       # TODO: PCA dimensionality for embeddings
umap_components = 2       # TODO: UMAP dimensionality

# Robu
n_pert = 10               # prediction-preserving perturbations per instance
max_tries = 40            # resampling budget per instance
noise_scale = 0.10        # TODO: std of the Gaussian input noise
robu_norm = "max"         # TODO: 'max' | 'ref_mean' | 'none' (normalization of d)

# explanation generation
ssim_as_distance = True   # use 1-SSIM as the distance; False = raw util.ssim
cache_dir = "cache"
out_dir = "results"
sen_r=0.1
sen_N=50
sg_r=0.2
sg_N=50


# Column names
COLS = ["Infid", "MaxSens",
        "Stab-PCA-KMeans", "Stab-PCA-Agglo", "Stab-UMAP-KMeans", "Stab-UMAP-Agglo",
        "Stab-MSE", "Stab-Cos", "Stab-SSIM",
        "Robu-MSE", "Robu-Cos", "Robu-SSIM", "Robu-UMAP"]
STAB_COLS, ROBU_COLS = COLS[2:9], COLS[9:13]

# display name -> (get_explanation_pdt method, is_smoothgrad, given_expl)
EXPLAINERS = {
    "Grad":    ("Grad", False, None),
    "IG":      ("Int_Grad", False, None),
    "GBP":     ("GBP", False, None),
    "SHAP":    ("SHAP", False, None),
    "Grad-SG": ("Smooth_Grad", True, "Grad"),
    "IG-SG":   ("Smooth_Grad", True, "Int_Grad"),
    "GBP-SG":  ("Smooth_Grad", True, "GBP"),
    "Square":  ("Square", False, None),          # reference baseline E(x) = x
}

CVIS = {"ari": adjusted_rand_score, "ami": adjusted_mutual_info_score, "v": v_measure_score}


# =============================================================================
# Explanation generation
# =============================================================================


def generate_explanations(name, spec, X, y, model, sg_r=None, sg_N=None,
                          binary_I=False, redo=False):
    path = os.path.join(cache_dir, f"E_{name}.npy")
    if os.path.exists(path) and not redo:
        return np.load(path)
    E = np.zeros(X.shape)
    for i in tqdm(range(len(X)), desc=f"[{name}] explanations"):
        img = X[i].reshape(1, 1, 28, 28).to(device)
        expl, _ = get_explanation_pdt(img, model, y[i], spec[0], sg_r=sg_r, sg_N=sg_N,
                                      given_expl=spec[2], binary_I=binary_I)
        E[i] = expl.reshape(28, 28)
    np.save(path, E)
    return E


def generate_perturbed(name, spec, X, model, sg_r=None, sg_N=None,
                          binary_I=False, redo=False):
    """Prediction-preserving Gaussian perturbations x' of x (argmax f(x') = argmax f(x));
    the label passed to the explainer is the (preserved) predicted class."""
    path = os.path.join(cache_dir, f"Epert_{name}.npy")
    if os.path.exists(path) and not redo:
        return np.load(path)
    model.eval()
    with torch.no_grad():
        base_pred = model(X.to(device)).argmax(1).cpu().numpy()
    rng = np.random.default_rng(seed)
    E = np.full((len(X), n_pert, 784), np.nan)
    for i in tqdm(range(len(X)), desc=f"[{name}] perturbation explanations"):
        kept, tries = 0, 0
        while kept < n_pert and tries < max_tries:
            tries += 1
            ximg = X[i].numpy().reshape(28, 28) + rng.normal(0.0, noise_scale, (28, 28))
            xt = torch.from_numpy(np.clip(ximg, 0.0, 1.0)).reshape(1, 1, 28, 28).to(device)
            with torch.no_grad():
                p = int(model(xt).argmax(1).item())
            if p != int(base_pred[i]):
                continue
            expl, _ = get_explanation_pdt(xt, model, y[i], spec[0], sg_r=sg_r, sg_N=sg_N,
                                given_expl=spec[2], binary_I=binary_I)
            E[i, kept] = expl.reshape(-1)
            kept += 1
    np.save(path, E)
    return E


# =============================================================================
# fStab estimator: cluster-count grid -> CVI -> aggregation
# =============================================================================

def stab_features(Fx, Fe, algo, cvi=None, agg=None):
    f = CVIS[cvi]
    scores = []
    for k in range(k_min, k_max + 1):
        if algo == "kmeans":
            px = sklearn.cluster.KMeans(k, n_init=10, random_state=seed).fit_predict(Fx)
            pe = sklearn.cluster.KMeans(k, n_init=10, random_state=seed).fit_predict(Fe)
        else:
            px = sklearn.cluster.AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(Fx)
            pe = sklearn.cluster.AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(Fe)
        scores.append(f(px, pe))
    return float(np.mean(scores) if agg == "mean" else np.max(scores))


def stab_precomputed(dX, dE, cvi=None, agg=None, linkage=None):
    f = CVIS[cvi]
    kw = {"metric": "precomputed", "linkage": linkage}
    scores = []
    for k in range(k_min, k_max + 1):
        px = sklearn.cluster.AgglomerativeClustering(n_clusters=k, **kw).fit_predict(dX)
        pe = sklearn.cluster.AgglomerativeClustering(n_clusters=k, **kw).fit_predict(dE)
        scores.append(f(px, pe))
    return float(np.mean(scores) if agg == "mean" else np.max(scores))


# =============================================================================
# fRobu estimator: 1 - mean(normalized d(E(x), E(x'))) over valid perturbations
# =============================================================================

def _ref_scale(E_base, variant):
    """Reference distance scale: mean distance between randomly paired base
    explanations (used when robu_norm='ref_mean'; 'max' uses max sampled d)."""
    perm = np.random.default_rng(seed).permutation(len(E_base))
    B = E_base[perm]
    if variant == "MSE":
        d = ((E_base - B) ** 2).mean(-1)
    elif variant == "Cos":
        num = (E_base * B).sum(-1)
        den = np.linalg.norm(E_base, axis=-1) * np.linalg.norm(B, axis=-1)
        d = 1.0 - num / np.clip(den, 1e-12, None)
    else:  # SSIM
        d = np.array([1.0 - ssim(E_base[i], B[i], data_range=1.0) for i in range(len(E_base))])
    return float(d.mean())


def robu_score(E_base, E_pert, variant):
    valid = ~np.isnan(E_pert).any(-1)                     # (N, M)
    if variant == "UMAP":
        idx = np.argwhere(valid)
        Eall = np.vstack([E_base, E_pert[valid[:, 0], valid[:, 1]]])
        emb = umap.UMAP(n_components=umap_components,
                        random_state=seed).fit_transform(Eall)
        b, p = emb[:len(E_base)], emb[len(E_base):]
        d = np.full(E_pert.shape[:2], np.nan)
        for kk, (i, j) in enumerate(idx):
            d[i, j] = np.linalg.norm(b[i] - p[kk])
    elif variant == "MSE":
        d = ((E_pert - E_base[:, None, :]) ** 2).mean(-1)
    elif variant == "Cos":
        num = (E_pert * E_base[:, None, :]).sum(-1)
        den = np.linalg.norm(E_pert, axis=-1) * np.linalg.norm(E_base, axis=-1)[:, None]
        d = 1.0 - num / np.clip(den, 1e-12, None)
    elif variant == "SSIM":
        d = np.full(E_pert.shape[:2], np.nan)
        for i in range(E_pert.shape[0]):
            for j in range(E_pert.shape[1]):
                if valid[i, j]:
                    s = ssim(E_base[i], E_pert[i, j], data_range=1.0)
                    d[i, j] = (1.0 - s) if ssim_as_distance else s
    else:
        raise ValueError(variant)
    dv = d[valid]
    scale = {"max": float(dv.max()), "ref_mean": _ref_scale(E_base, variant)}.get(robu_norm, 1.0)
    return float(1.0 - dv.mean() / scale)


# =============================================================================
# Distance matrices (cached — SSIM on 1000x1000 is the slow part)
# =============================================================================

def make_ssim_metric():
    def m(a, b):
        s = ssim(a, b, data_range=1.0)
        return (1.0 - s) if ssim_as_distance else s
    return m


def precomputed_matrices(name, E_flat, X_flat):
    dX, dE = {}, {}
    for tag, metric in [("MSE", "sqeuclidean"), ("Cos", "cosine")]:
        dX[tag] = pairwise_distances(X_flat, metric=metric, n_jobs=-1)
        dE[tag] = pairwise_distances(E_flat, metric=metric, n_jobs=-1)
    pX = os.path.join(cache_dir, "dX_SSIM.npy")
    dX["SSIM"] = np.load(pX) if os.path.exists(pX) else \
        pairwise_distances(X_flat, metric=make_ssim_metric(), n_jobs=-1)
    if not os.path.exists(pX):
        np.save(pX, dX["SSIM"])
    pE = os.path.join(cache_dir, f"dE_{name}_SSIM.npy")
    dE["SSIM"] = np.load(pE) if os.path.exists(pE) else \
        pairwise_distances(E_flat, metric=make_ssim_metric(), n_jobs=-1)
    if not os.path.exists(pE):
        np.save(pE, dE["SSIM"])
    return dX, dE


# =============================================================================
# Main
# =============================================================================


# def calibrate_stab(reps):
#     results = []
#     for cvi, agg, linkage in itertools.product(
#             ["ari", "ami", "v"], ["mean", "max"], ["average", "complete", "single"]):
#         deltas = []
#         for name, r in reps.items():
#             s = [stab_features(r["X_pca"], r["E_pca"], "kmeans", cvi, agg),
#                  stab_features(r["X_pca"], r["E_pca"], "agglo", cvi, agg)]
#             if r["X_umap"] is not None:
#                 s += [stab_features(r["X_umap"], r["E_umap"], "kmeans", cvi, agg),
#                       stab_features(r["X_umap"], r["E_umap"], "agglo", cvi, agg)]
#             else:
#                 s += [np.nan, np.nan]
#             s += [stab_precomputed(r["dX"]["MSE"], r["dE"]["MSE"], cvi, agg, linkage),
#                   stab_precomputed(r["dX"]["Cos"], r["dE"]["Cos"], cvi, agg, linkage),
#                   stab_precomputed(r["dX"]["SSIM"], r["dE"]["SSIM"], cvi, agg, linkage)]
#             deltas.append(np.abs(np.array(s) - np.array(REFERENCE[name][2:9])))
#         mae = np.nanmean(np.concatenate(deltas))
#         results.append((mae, cvi, agg, linkage))
#         print(f"cvi={cvi:4s} agg={agg:4s} linkage={linkage:8s} -> stab-MAE {mae:.4f}")
#     best = min(results)
#     print(f"\nBEST: cvi={best[1]}, agg={best[2]}, linkage={best[3]} (MAE {best[0]:.4f})")



def main():
    sa_args = Args(config.args)
    model = loader.mnist_load_model(f"saliency_evaluation/{sa_args.model}",
                                    state_dict=True, tf=True).to(device)
    model.eval()
    _, test_loader = loader.mnist_loaders(batch_size=batch_size, N=N, N_test=N)

    Xs, ys, n = [], [], 0
    for X, y in test_loader:
        y = y.long()
        if y.dim() == 2:
            y = y.squeeze(1)
        Xs.append(X); ys.append(y); n += len(X)
        if n >= N:
            break
    X, y = torch.cat(Xs)[:N], torch.cat(ys)[:N]
    with torch.no_grad():
        acc = (model(X.to(device)).argmax(1).cpu() == y).float().mean().item()
    print(f"Pretrained model accuracy on the {N} evaluation samples: {acc:.4f}")

    X_flat = X.reshape(N, -1).cpu().numpy()
    names = list(EXPLAINERS)
    rows, reps = {}, {}
    dX_shared = None
    _, test_loader = loader.mnist_loaders(batch_size=batch_size, N=1, N_test=1) # for evaluate_infid_sen

    for name in names:
        spec = EXPLAINERS[name]
        if name == "SHAP":
            print("WARNING: SHAP (KernelSHAP, 784 features) is very slow — "
                  f"~{N}*(1+{n_pert}) explanation calls.")

        # 1) explanations
        E = generate_explanations(name, spec, X, y, model, sg_r=sg_r, sg_N=sg_N, binary_I=binary_I)
        E_flat = E.reshape(N, -1)

        # 2) Inf / MS
        if spec[1]:
            infid, maxsen = evaluate_infid_sen(test_loader, model, spec[0], pert,
                                               sen_r, sen_N, sg_r, sg_N, given_expl=spec[2])
        else:
            infid, maxsen = evaluate_infid_sen(test_loader, model, spec[0], pert,
                                               sen_r, sen_N)

        # 3) representations for fStab
        X_pca = PCA(pca_components, random_state=seed).fit_transform(X_flat)
        E_pca = PCA(pca_components, random_state=seed).fit_transform(E_flat)
        X_umap = E_umap = None
        if umap is not None:
            X_umap = umap.UMAP(n_components=umap_components,
                               random_state=seed).fit_transform(X_flat)
            E_umap = umap.UMAP(n_components=umap_components,
                               random_state=seed).fit_transform(E_flat)
        else:
            print("WARNING: umap-learn missing — UMAP columns will be NaN.")
        dX_shared = dX_shared or precomputed_matrices("X", X_flat, X_flat)[0]
        dE = precomputed_matrices(name, E_flat, X_flat)[1]

        s = [stab_features(X_pca, E_pca, "kmeans"),
             stab_features(X_pca, E_pca, "agglo")]
        s += ([np.nan, np.nan] if X_umap is None else
              [stab_features(X_umap, E_umap, "kmeans"),
               stab_features(X_umap, E_umap, "agglo")])
        s += [stab_precomputed(dX_shared["MSE"], dE["MSE"]),
              stab_precomputed(dX_shared["Cos"], dE["Cos"]),
              stab_precomputed(dX_shared["SSIM"], dE["SSIM"])]

        # 4) fRobu
        E_pert = generate_perturbed(name, spec, X, model, sg_r=sg_r, sg_N=sg_N, binary_I=binary_I, redo=redo)
        r = [robu_score(E_flat, E_pert, v) for v in ["MSE", "Cos", "SSIM", "UMAP"]]

        rows[name] = [float(infid), float(maxsen)] + s + r
        reps[name] = dict(X_pca=X_pca, E_pca=E_pca, X_umap=X_umap, E_umap=E_umap,
                          dX=dX_shared, dE=dE)
        print(f"[{name}] " + "  ".join(f"{c}={v:.4f}" for c, v in zip(COLS, rows[name])))

    df = pd.DataFrame.from_dict(rows, orient="index", columns=COLS)
    df.to_csv(os.path.join(out_dir, "MNIST.csv"))
    df.round(2).to_csv(os.path.join(out_dir, "MNIST_rounded.csv"))
    corr = df.corr(method="pearson")
    corr.to_csv(os.path.join(out_dir, "MNIST_correlations.csv"))
    print("\n=== Table III (rounded) ===\n", df.round(2))

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9.5, 8))
        im = ax.imshow(corr.to_numpy(dtype=float), cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(COLS))); ax.set_xticklabels(COLS, rotation=90, fontsize=7)
        ax.set_yticks(range(len(COLS))); ax.set_yticklabels(COLS, fontsize=7)
        for i in range(len(COLS)):
            for j in range(len(COLS)):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=5)
        fig.colorbar(im); fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig1_heatmap.png"), dpi=200)
    except Exception as e:
        print("heatmap skipped:", e)


    # if cli.calibrate:
    #     calibrate_stab(reps)

if __name__ == '__main__':
    main()