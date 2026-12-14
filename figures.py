#!/usr/bin/env python3
"""
figures_tabular.py — eye-catcher figures for the tabular (MIMIC) experiments.

Stages (--stage all runs everything):
  clouds    PCA point clouds of MIMIC explanations E(x) (clean) and E(x~)
            (prediction-preserving tabular perturbations via
            tabular_metrics.sample_perturbations), before vs. after CRMO in a
            SHARED embedding, colored by input-space KMeans clusters, with
            per-perturbation displacement arrows and a displacement histogram
            (the fRobu quantity).
  stab      The fStab estimator made visible: KMeans partition-agreement grids
            (ARI / AMI / V-measure over the (k1, k2) grid, k in [--min-k,
            --max-k]) between input-space and explanation-space clusterings,
            before vs. after CRMO. The grid maximum is the reported fStab.
  features  Per-feature attributions before vs. after CRMO: one high-risk
            patient (signed, top units) and the cohort-mean |attribution|
            profile. One-hot column groups are aggregated to their original
            feature (same unit definition as faithfulness_correlation).
  shift     Alluvial (Sankey) view of the clustering shift caused by CRMO:
            explanation-space KMeans clusters before CRMO -> input-space
            clusters -> after CRMO, ribbons colored by the patient's input
            cluster; annotated ARIs quantify the alignment gain (the fStab
            story at a fixed k = --shift-k).

Protocol mirrors (identical formulas + seeding to the pipeline modules):
  fRobu  robustness.robustness_torch: m instances x k prediction-preserving
         perturbations (std = delta * feature std), mean(1 - ||E(x)-E(x')||_2
         / z_E), z_E = 0.95-quantile of pairwise explanation distances
         (crmo.compute_maxv). Implemented locally to keep the import graph
         light; perturbations are regenerated with the same seeded
         sample_perturbations, so values match the pipeline for the same
         seed / m / k / delta.
  fStab  stability.stability(...).max(): KMeans(X) vs KMeans(E) agreement
         (ARI/AMI/V) maximized over the (k1, k2) grid. Local mirror for the
         same reason.

The perturbations x~ are filtered once under the NATURAL (pre-CRMO) model and
kept FIXED, so the before/after panels use identical inputs (same idea as the
fixed_mask argument of robustness_torch).

The CRMO-finetuned model is cached under cache/ (delete the file or set retrain to refit).
Outputs (PNG + PDF) go to results/figures/.
"""
from __future__ import annotations

import copy
import os
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             homogeneity_completeness_v_measure)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from tqdm import tqdm

from crmo import CRMO, _predict_classes, compute_maxv, make_explainer
from tabular_metrics import evaluate_exp_quality, sample_perturbations

import matplotlib
matplotlib.use("Agg")  # headless-safe: never opens a window, never calls plt.show()
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Patch
from matplotlib.path import Path
from scipy.optimize import linear_sum_assignment

# =============================================================================
# Global style (kept identical to figures.py so the paper figures match)
# =============================================================================
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 400,
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
})

TAB10 = plt.cm.tab10(np.linspace(0, 1, 10))
POINT_COLS = TAB10          # cluster / class colors in the cloud panels
BEFORE_C = "0.55"           # 'before CRMO' bars/histograms: neutral gray
AFTER_C = TAB10[0]          # 'after CRMO' bars/histograms: accent blue

# matches tabular.py: everything runs in float64
torch.set_default_dtype(torch.float64)

CSV_PATH = os.path.join(
    "data",
    "classified_cohort_XGBoost_scaled_complete_avg_cohort_oversampling_smote_11_44_52.csv")

# verbatim from tabular.py
ORIG_COLUMNS = ['age', 'Anion Gap', 'Bicarbonate', 'Chloride (whole blood)',
                'Creatinine', 'electivesurgery', 'gcs', 'gender', 'Heart Rate',
                'mechvent', 'O2 saturation pulseoxymetry', 'oasis',
                'Sodium (whole blood)', 'stroke_type', 'White Blood Cells',
                'admission_type', 'dbsource', 'ethnicity']

FEATURE_COLUMNS = ['age', 'Anion Gap', 'Bicarbonate', 'Chloride (whole blood)',
                   'Creatinine', 'electivesurgery', 'gcs', 'gender', 'Heart Rate',
                   'mechvent', 'O2 saturation pulseoxymetry', 'oasis',
                   'Sodium (whole blood)', 'stroke_type', 'White Blood Cells',
                   'admission_type_0', 'admission_type_1', 'admission_type_2',
                   'dbsource_-1', 'dbsource_0', 'dbsource_1', 'ethnicity_0',
                   'ethnicity_1', 'ethnicity_2', 'ethnicity_3', 'ethnicity_4',
                   'ethnicity_5']


stage="all" # choices=["clouds", "stab", "features", "all"]
EXPLAINERS = ["grad", "ixg", "smoothgrad", "smoothgrad_sq", "ig", "gradshap"]
explainer="grad"
n_eval=1000
n_cloud=100
k_cloud=3
n_clusters=4
color_by="class" # choices=["cluster", "class"]
top_k=8
shift_k=4 # k for the before/after clustering-shift alluvial

# protocol constants (defaults = tabular.py)
delta = 0.2                 # perturbation radius used by the metrics
rob_m = 64                      # number of sampled instances (robustness)
rob_k = 100                     # perturbations per instance
subset_n = 100              # evaluation subset size
n_subsets = 50              # random removal subsets per instance (faithfulness)

s_algorithm=KMeans          # Stability parameters
min_k=2
max_k=10

# CRMO
crmo_lr = 1e-3              # CRMO learning rate (use same optimizer for momentum)
epochs = 3
lambda_s=1.0
lambda_r=1.0
crmo_batch=64
n_train=2048

pretrain_epochs=100
lr=1e-3
batch=64

# extras
quality_subset=100
seed=199
retrain=False
out_dir=os.path.join("results", "figures")

torch.manual_seed(seed)
np.random.seed(seed)
os.makedirs(out_dir, exist_ok=True)

# =============================================================================
# Small helpers
# =============================================================================

def _np(t):
    return t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)


def save(fig, name, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"[figures] wrote {path}")
    plt.close(fig)


def _match_columns(columns, orig_columns):
    """Verbatim replica of util.match_columns (avoids the heavy util import)."""
    matching = {}
    for i, c_new in enumerate(columns):
        for j, c_old in enumerate(orig_columns):
            if c_new.startswith(c_old):
                matching.setdefault(j, []).append(i)
    return matching


def build_feature_units(columns, orig_columns):
    """Feature units = single numeric/binary columns + whole OHE groups, in the
    same order as tabular.py (num_idx then ohe_groups). Returns
    (num_idx, ohe_groups, units, unit_names)."""
    matching = _match_columns(columns, orig_columns)
    ohe_groups = [v for v in matching.values() if len(v) > 1]
    num_idx = [i for i in range(len(columns))
               if all(i not in g for g in ohe_groups)]
    rev = {tuple(v): k for k, v in matching.items()}
    units, names = [], []
    for i in num_idx:
        units.append([i])
        names.append(columns[i])
    for g in ohe_groups:
        units.append(list(g))
        names.append(orig_columns[rev[tuple(g)]])
    return num_idx, ohe_groups, units, names


def unit_attributions(E, units):
    """Per-unit attributions: numeric columns keep their value, OHE groups are
    summed (same aggregation as faithfulness_correlation's unit_phi)."""
    return torch.stack([E[:, cols].sum(dim=1) for cols in units], dim=1)


# =============================================================================
# Data / model (verbatim setup from tabular.py)
# =============================================================================

def load_mimic():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"MIMIC cohort CSV not found at '{CSV_PATH}' -- see the Data "
            "section of README.md for how to obtain and place it.")
    df = pd.read_csv(CSV_PATH)
    X_df = df[FEATURE_COLUMNS]
    y_df = df[["class"]]
    X_train, X_val, y_train, y_val = train_test_split(
        X_df.values, y_df.values, test_size=0.2, random_state=42,
        stratify=y_df.values)
    return (torch.tensor(X_train), torch.tensor(y_train),
            torch.tensor(X_val), torch.tensor(y_val), list(X_df.columns))


class Classifier(nn.Module):
    """Verbatim from tabular.py."""

    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.Dropout(0.3),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

    def predict(self, x):
        return self(x)


def val_accuracy(model, X_val, y_val):
    model.eval()
    with torch.no_grad():
        pred = (model(X_val) >= 0.5).float()
        return float((pred == y_val).float().mean())


def pretrain_classifier(X_train, y_train, X_val, y_val, epochs, batch_size, lr, seed):
    """Same protocol as tabular.py: BCELoss, class-weighted sampler, best-val
    checkpoint. Returns (model, criterion, optimizer, best_val_acc)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    classes, counts = torch.unique(y_train, return_counts=True)
    cnt = {int(c): float(v) for c, v in zip(classes, counts)}
    w = [float(len(y_train)) / cnt[int(t[0])] for t in y_train]
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size,
                        sampler=WeightedRandomSampler(w, len(w)))
    model = Classifier(X_train.shape[1])
    criterion = nn.BCELoss()
    optimizer = Adam(model.parameters(), lr=lr)
    best_acc, best_state = -1.0, None
    pbar = tqdm(range(epochs), desc="pretrain")
    for epoch in pbar:
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        acc = val_accuracy(model, X_val, y_val)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        pbar.set_description(f"pretrain {epoch + 1}/{epochs} | "
                             f"val acc {acc:.4f} (best {best_acc:.4f})")
    model.load_state_dict(best_state)
    model.eval()
    return model, criterion, optimizer, best_acc


def crmo_finetune(model, optimizer, criterion, X_tr, y_tr, num_idx, ohe_groups):
    """Finetune `model` in place with CRMO (so the passed optimizer's parameter
    references stay valid -- tabular.py does the same), and cache the result.
    The caller keeps a deepcopy made BEFORE this call as the 'before' model."""
    tag = (f"{explainer}_ls{lambda_s:g}_lr{lambda_r:g}"
           f"_ep{epochs}_n{len(X_tr)}_d{delta:g}_s{seed}")
    path = os.path.join("cache", f"crmo_mimic_{tag}.pt")
    if os.path.exists(path) and not retrain:
        cached = Classifier(X_tr.shape[1])
        cached.load_state_dict(torch.load(path, map_location="cpu"))
        cached.eval()
        print(f"[crmo] loaded cached finetuned model: {path}")
        return cached
    optimizer.param_groups[0]["lr"] = crmo_lr  # same optimizer as tabular.py
    model, _ = CRMO(model, X_tr, y_tr, explainer, criterion,
                    num_idx, ohe_groups,
                    delta=delta, lambda_s=lambda_s,
                    lambda_r=lambda_r, m=rob_m, k=rob_k,
                    batch_size=crmo_batch, epochs=epochs,
                    seed=seed, optimizer=optimizer, log_every=5)
    model.eval()
    os.makedirs("cache", exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"[crmo] finetuned model cached: {path}")
    return model


def make_explainer_fn(name, model, seed):
    """Bound explain(X) -> (n, f) tensor; the seed is reset before every call so
    stochastic explainers (smoothgrad, gradshap) draw identical noise for
    paired E(x) / E(x~) and before/after computations."""
    fn = make_explainer(name, model)

    def explain(X):
        torch.manual_seed(seed)
        return fn(X).detach()
    return explain


# =============================================================================
# Local mirrors of the pipeline estimators (same formulas + seeding)
# =============================================================================

def stability_grid(X, E, min_k, max_k, seed):
    """Mirror of stability.stability + compute_cvi: KMeans partitions of X and
    of E on the k-grid; scores[0/1/2] = ARI/AMI/V over the full (k1, k2) grid.
    The reported fStab is scores.max()."""
    Xnp, Enp = _np(X), _np(E)
    ks = list(range(min_k, max_k + 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        A = {k: KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Xnp)
             for k in ks}
        B = {k: KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Enp)
             for k in ks}
    s = np.zeros((3, len(ks), len(ks)))
    for a, k1 in enumerate(ks):
        for b, k2 in enumerate(ks):
            s[0, a, b] = adjusted_rand_score(A[k1], B[k2])
            s[1, a, b] = adjusted_mutual_info_score(A[k1], B[k2])
            s[2, a, b] = homogeneity_completeness_v_measure(A[k1], B[k2])[2]
    return s


def robustness_mirror(X, model, explain, E, num_idx, ohe_groups, maxv,
                      m, k, delta, seed, fixed_mask=None):
    """Mirror of robustness.robustness_torch (details=True): identical seeded
    sampling (RandomState + torch.Generator -> sample_perturbations) and
    prediction-preserving filter; fRobu = mean(1 - ||E(x)-E(x')||_2 / maxv).
    fixed_mask reproduces the fixed/common-mask comparison."""
    rs = np.random.RandomState(seed)
    g = torch.Generator().manual_seed(seed)
    n, f = X.shape
    idx = torch.from_numpy(rs.randint(0, n, size=m))
    pert = sample_perturbations(X[idx], k, num_idx, ohe_groups,
                                noise_std=delta, g=g)
    X_pert_all = (X[idx].unsqueeze(1) - pert).reshape(-1, f)
    with torch.no_grad():
        cls_orig = _predict_classes(model(X[idx]))
        cls_pert = _predict_classes(model(X_pert_all))
    cur_mask = cls_pert == cls_orig.repeat_interleave(k)
    E_X = E[idx]

    def disp(mask):
        rows = torch.nonzero(mask, as_tuple=True)[0] // k
        Ep = explain(X_pert_all[mask])
        return (E_X[rows] - Ep).norm(dim=-1) / maxv

    d = disp(cur_mask)
    out = {"robustness": float((1 - d).mean()), "valid_rate": float(cur_mask.float().mean()),
           "mask": cur_mask}
    if fixed_mask is not None:
        sel = cur_mask | fixed_mask  # same union semantics as robustness_torch
        rows = torch.nonzero(sel, as_tuple=True)[0]
        d_sel = disp(sel)
        fixed_vals = fixed_mask[rows]
        out["robustness_fixed"] = (float((1 - d_sel[fixed_vals]).mean())
                                   if fixed_vals.any() else float("nan"))
    return out


# =============================================================================
# Figure 1: explanation point clouds (clean vs. perturbed, before/after CRMO)
# =============================================================================

def fig_clouds(E_sb, E_spb, E_sa, E_spa, rows, color_labels, maxv, out_dir):
    Eb, Epb, Ea, Epa = (_np(t) for t in (E_sb, E_spb, E_sa, E_spa))
    disp_b = np.linalg.norm(Epb - Eb[rows], axis=1) / maxv
    disp_a = np.linalg.norm(Epa - Ea[rows], axis=1) / maxv
    frb, fra = 1.0 - disp_b.mean(), 1.0 - disp_a.mean()
    red = 100 * (1 - disp_a.mean() / disp_b.mean()) if disp_b.mean() > 0 else 0.0
    print(f"[clouds] fRobu before {frb:.3f} -> after {fra:.3f}; mean relative "
          f"displacement {disp_b.mean():.3f} -> {disp_a.mean():.3f} "
          f"({red:.0f}% reduction)")

    # shared embedding: ONE PCA fit over all four groups
    emb = PCA(n_components=2, random_state=seed).fit_transform(
        np.vstack([Eb, Epb, Ea, Epa]))
    s0, s1, s2 = len(Eb), len(Epb), len(Ea)
    b2d, pb2d = emb[:s0], emb[s0:s0 + s1]
    a2d, pa2d = emb[s0 + s1:s0 + s1 + s2], emb[s0 + s1 + s2:]

    pcols = [POINT_COLS[min(int(c), 9)] for c in color_labels]
    fr_txt_b = r"$\widehat{f}_{\mathrm{Robu}}$ = " + f"{frb:.2f}"
    fr_txt_a = r"$\widehat{f}_{\mathrm{Robu}}$ = " + f"{fra:.2f}"

    fig = plt.figure(figsize=(7.6, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.78], wspace=0.28,
                          left=0.06, right=0.985, top=0.80, bottom=0.22)
    panels = [(b2d, pb2d, disp_b, fr_txt_b, "Before CRMO"),
              (a2d, pa2d, disp_a, fr_txt_a,
               f"After CRMO ($\\lambda_s$={lambda_s:g}, "
               f"$\\lambda_r$={lambda_r:g})")]
    for col, (b2, pb2, disp, fr_txt, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        for i in range(len(pb2)):  # displacement arrows E(x) -> E(x~)
            ax.annotate("", xy=pb2[i], xytext=b2[rows[i]], zorder=1,
                        arrowprops=dict(arrowstyle="-|>", mutation_scale=4.5,
                                        lw=0.55, color="0.45", alpha=0.45))
        ax.scatter(b2[:, 0], b2[:, 1], c=pcols[:len(b2)], s=30, alpha=0.9,
                   linewidths=0.4, edgecolors="white", zorder=3)
        ax.scatter(pb2[:, 0], pb2[:, 1], c=[pcols[r] for r in rows], s=14,
                   alpha=0.30, linewidths=0, zorder=2)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        if col == 0:
            ax.set_xlabel("PC 1")
            ax.set_ylabel("PC 2")
            ax.scatter([], [], s=30, c="0.3", label="$x$ (clean)")
            ax.scatter([], [], s=18, c="0.75", label=r"$\tilde{x}$ (perturbed)")
            ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.3)
        if col == 1:
            ax.set_xlabel("PC 1")
            ax.set_ylabel("PC 2")
        ax.text(0.98, 0.03, fr_txt, transform=ax.transAxes, ha="right",
                va="bottom", fontsize=8, color="0.2",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.8", lw=0.5))

    axh = fig.add_subplot(gs[0, 2])
    bins = np.linspace(0, max(disp_b.max(), disp_a.max()) * 1.02 + 1e-12, 30)
    axh.hist(disp_b, bins=bins, density=True, color=BEFORE_C, alpha=0.65,
             label="Before")
    axh.hist(disp_a, bins=bins, density=True, color=AFTER_C, alpha=0.65,
             label="After")
    axh.set_xlabel(r"$\|E(\tilde{x})-E(x)\|_2\,/\,z_E$")
    axh.set_ylabel("density")
    axh.legend(loc="upper right")
    axh.text(0.96, 0.80, f"$-${red:.0f}" + r"$\%$", transform=axh.transAxes,
             ha="right", va="top", fontsize=10, color=AFTER_C, fontweight="bold")

    uniq = sorted({int(c) for c in color_labels})
    name = (lambda c: f"cluster {c}") if color_by == "cluster" \
        else (lambda c: f"class {c}")
    handles = [plt.Line2D([], [], marker="o", ls="", color=POINT_COLS[min(c, 9)],
                          label=name(c)) for c in uniq]
    fig.legend(handles=handles, ncol=min(len(handles), 5), loc="lower center",
               bbox_to_anchor=(0.44, -0.01), columnspacing=1.0, handletextpad=0.2)
    fig.suptitle(f"MIMIC explanations under prediction-preserving "
                 f"perturbations ($\\delta$={delta:g}, {explainer})",
                 fontsize=9, y=0.97)
    save(fig, "mimic_pointclouds_before_after_crmo", out_dir)


# =============================================================================
# Figure 2: stability grids (ARI / AMI / V) before vs. after CRMO
# =============================================================================

def fig_stability_grids(Sb, Sa, min_k, max_k, out_dir):
    ks = list(range(min_k, max_k + 1))
    names = ["ARI", "AMI", "V-measure"]
    n = len(ks)

    # ONE shared color scale across all six panels (ARI/AMI/V are all
    # agreement scores bounded above by 1) -> a single slim colorbar instead
    # of three per-column bars that squeeze the heatmaps.
    vmin = float(min(0.0, Sb.min(), Sa.min()))

    fig = plt.figure(figsize=(8.6, 5.2))
    # rows 0/1: the two heatmap rows; row 2: a full-width strip for the
    # shared colorbar. Manual gridspec -> no tight_layout interference.
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.055],
                          left=0.09, right=0.985, top=0.86, bottom=0.17,
                          wspace=0.22, hspace=0.38)
    axes = [[fig.add_subplot(gs[i, j]) for j in range(3)] for i in range(2)]
    im = None
    for j in range(3):
        for i, (S, stage) in enumerate(((Sb, "Before CRMO"), (Sa, "After CRMO"))):
            ax = axes[i][j]
            im = ax.imshow(S[j], vmin=vmin, vmax=1.0, cmap="viridis",
                           origin="lower")
            ax.set_xticks(range(n))
            ax.set_xticklabels(ks)
            ax.set_yticks(range(n))
            ax.set_yticklabels(ks)
            if i == 1:
                ax.set_xlabel("k — input-space clustering")
            if j == 0:
                ax.set_ylabel(f"{stage}\nk — explanation clustering")
            ax.set_title(f"{names[j]}  (max {S[j].max():.2f})", fontsize=8.5)

    # shared horizontal colorbar spanning the full width, below both rows
    cax = fig.add_subplot(gs[2, :])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks(sorted({round(vmin, 2), 0.0, 0.25, 0.5, 0.75, 1.0}))
    cb.set_label("clustering agreement", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle(f"Input/explanation clustering agreement on MIMIC "
                 f"({explainer})", fontsize=9.5, y=0.97)
    save(fig, "mimic_stability_grids_before_after_crmo", out_dir)


# =============================================================================
# Figure 3: per-feature attributions before vs. after CRMO
# =============================================================================

def fig_feature_attributions(before, E_b, E_a, X_eval, units, unit_names,
                             out_dir, topk):
    U_b = unit_attributions(E_b, units)
    U_a = unit_attributions(E_a, units)
    with torch.no_grad():
        probs = before(X_eval).squeeze(1)
        patient = int(probs.argmax())
        prob = float(probs[patient])
    topk = min(topk, len(units))
    ypos = np.arange(topk)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 0.34 * topk + 1.5))

    # ---- one high-risk patient, signed attributions ----
    order = torch.argsort(U_b[patient].abs(), descending=True)[:topk]
    ax1.barh(ypos - 0.19, _np(U_b[patient][order]), height=0.38, color=BEFORE_C,
             label="Before CRMO")
    ax1.barh(ypos + 0.19, _np(U_a[patient][order]), height=0.38, color=AFTER_C,
             label="After CRMO")
    ax1.set_yticks(ypos)
    ax1.set_yticklabels([unit_names[int(i)] for i in order], fontsize=7.5)
    ax1.invert_yaxis()
    ax1.axvline(0.0, color="0.6", lw=0.8)
    ax1.set_xlabel("attribution")
    ax1.set_title(f"high-risk patient ($\\hat{{p}}$ = {prob:.2f})", fontsize=9)
    ax1.legend(loc="lower left", fontsize=7)

    # ---- cohort-mean |attribution| profile ----
    mb = _np(U_b.abs().mean(dim=0))
    ma = _np(U_a.abs().mean(dim=0))
    order2 = np.argsort(mb)[::-1][:topk]
    ax2.barh(ypos - 0.19, mb[order2], height=0.38, color=BEFORE_C)
    ax2.barh(ypos + 0.19, ma[order2], height=0.38, color=AFTER_C)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels([unit_names[i] for i in order2], fontsize=7.5)
    ax2.invert_yaxis()
    ax2.axvline(0.0, color="0.6", lw=0.8)
    ax2.set_xlabel(r"cohort mean $|E(x)|$")
    ax2.set_title("cohort-average importance", fontsize=9)

    fig.tight_layout()
    save(fig, "mimic_feature_attributions_before_after_crmo", out_dir)


# =============================================================================
# Figure 4: alluvial view of the clustering shift before -> after CRMO
# =============================================================================

def _kmeans_labels(M, k, seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(_np(M))


def _hungarian_match(labels, labels_ref, k):
    """Resolve KMeans' arbitrary label permutation: map each cluster of
    `labels` to the reference cluster with which it overlaps most (bijection
    via Hungarian assignment on the overlap matrix)."""
    C = np.zeros((k, k), dtype=np.int64)
    for a in range(k):
        for r in range(k):
            C[a, r] = int(np.sum((labels == a) & (labels_ref == r)))
    rows, cols = linear_sum_assignment(-C)
    match = np.zeros(k, dtype=int)
    match[rows] = cols
    return match


def _sankey_ribbon(ax, x0, y0a, y0b, x1, y1a, y1b, color, alpha=0.45):
    """Filled cubic-Bezier band between two bar segments (Sankey flow)."""
    xm = 0.5 * (x0 + x1)
    path = Path([(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a),
                 (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)],
                [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
                 Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
                 Path.CLOSEPOLY])
    ax.add_patch(mpatches.PathPatch(path, facecolor=color, edgecolor="none",
                                    alpha=alpha, lw=0))


def fig_cluster_shift(X_eval, E_b, E_a, out_dir):
    """
    Alluvial (Sankey): E(x)-clusters BEFORE -> input clusters X -> AFTER.
    All partitions are KMeans(k = --shift-k); explanation clusters are
    Hungarian-matched to the input clusters, and bars are drawn in matched
    order, so a flow at the same height kept its (matched) cluster. Ribbon
    color = the patient's INPUT cluster (traced through the whole diagram):
    left-side tangles vs. right-side diagonality = the fStab alignment gain.
    """
    labels_x = _kmeans_labels(X_eval, shift_k, seed)        # reference: input space
    labels_b = _kmeans_labels(E_b, shift_k, seed + 1)       # before CRMO
    labels_a = _kmeans_labels(E_a, shift_k, seed + 2)       # after CRMO
    b_al = _hungarian_match(labels_b, labels_x, shift_k)[labels_b]
    a_al = _hungarian_match(labels_a, labels_x, shift_k)[labels_a]

    # ARIs are permutation-invariant -> computed on the RAW labels
    ari_b = adjusted_rand_score(labels_x, labels_b)
    ari_a = adjusted_rand_score(labels_x, labels_a)
    ari_ba = adjusted_rand_score(labels_b, labels_a)
    keep = float(np.mean(b_al == a_al))
    print(f"[shift] ARI(E, x): before {ari_b:.3f} -> after {ari_a:.3f}; "
          f"partition shift ARI(E_before, E_after) = {ari_ba:.3f}; "
          f"{keep * 100:.1f}% of patients kept their matched cluster")

    n_total = len(labels_x)
    nb = np.array([int(np.sum(b_al == c)) for c in range(shift_k)])
    nx = np.array([int(np.sum(labels_x == c)) for c in range(shift_k)])
    na = np.array([int(np.sum(a_al == c)) for c in range(shift_k)])
    flow_lm = np.array([[int(np.sum((b_al == c) & (labels_x == r)))
                         for r in range(shift_k)] for c in range(shift_k)])
    flow_mr = np.array([[int(np.sum((labels_x == r) & (a_al == c2)))
                         for c2 in range(shift_k)] for r in range(shift_k)])

    gap = 0.03 * n_total

    def _tops(sizes):
        tops, y = [], 0.0
        for s in sizes:
            tops.append(y)
            y += s + gap
        return tops, y - gap

    tops_b, _ = _tops(nb)
    tops_x, _ = _tops(nx)
    tops_a, _ = _tops(na)
    H = float(max(nb.sum(), nx.sum(), na.sum()))

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    xs, w = (0.0, 1.0, 2.0), 0.16

    # ---- ribbons first (bars drawn on top for clean edges) ----
    off_l, off_in = list(tops_b), list(tops_x)
    off_out, off_r = list(tops_x), list(tops_a)
    for r in range(shift_k):      # BEFORE -> X, color = input cluster r
        for c in range(shift_k):
            m = flow_lm[c, r]
            if m == 0:
                continue
            y0, y1 = off_l[c], off_in[r]
            off_l[c], off_in[r] = y0 + m, y1 + m
            _sankey_ribbon(ax, xs[0] + w, y0, y0 + m, xs[1], y1, y1 + m,
                           color=POINT_COLS[r % 10])
    for r in range(shift_k):      # X -> AFTER, same color tracing
        for c2 in range(shift_k):
            m = flow_mr[r, c2]
            if m == 0:
                continue
            y0, y1 = off_out[r], off_r[c2]
            off_out[r], off_r[c2] = y0 + m, y1 + m
            _sankey_ribbon(ax, xs[1] + w, y0, y0 + m, xs[2], y1, y1 + m,
                           color=POINT_COLS[r % 10])

    # ---- bars (matched order: level i <-> matched to input cluster X_i) ----
    for x, tops, sizes in ((xs[0], tops_b, nb), (xs[1], tops_x, nx),
                           (xs[2], tops_a, na)):
        for c in range(shift_k):
            if sizes[c] == 0:
                continue
            ax.add_patch(mpatches.Rectangle((x, tops[c]), w, sizes[c],
                                            facecolor=POINT_COLS[c % 10],
                                            edgecolor="white", lw=0.8, zorder=3))

    # ---- labels: B_i / X_i / A_i + sizes ----
    for x, tops, sizes, tag, side in ((xs[0], tops_b, nb, "B", "left"),
                                      (xs[2], tops_a, na, "A", "right")):
        for c in range(shift_k):
            if sizes[c] == 0:
                continue
            ax.text(x - 0.04 if side == "left" else x + w + 0.04,
                    tops[c] + sizes[c] / 2, f"{tag}{c} ({sizes[c]})",
                    ha="right" if side == "left" else "left", va="center",
                    fontsize=7, color="0.25")
    for c in range(shift_k):
        if nx[c] > 0.04 * H:
            ax.text(xs[1] + w / 2, tops_x[c] + nx[c] / 2, f"X{c}",
                    ha="center", va="center", fontsize=7, color="white",
                    fontweight="bold", zorder=4)

    # ---- headers + ARI annotations (outside the data area) ----
    for x, title, ari in ((xs[0], "E(x) clusters\nBEFORE CRMO", ari_b),
                          (xs[1], "input clusters\n(KMeans on $x$)", None),
                          (xs[2], "E(x) clusters\nAFTER CRMO", ari_a)):
        ax.text(x + w / 2, H + 5.4 * gap, title, ha="center", va="bottom",
                fontsize=8, fontweight="bold", linespacing=1.25)
        if ari is not None:
            ax.text(x + w / 2, H + 4.0 * gap, f"ARI vs. $x$: {ari:.2f}",
                    ha="center", va="bottom", fontsize=8, color="0.25")
    ax.text(xs[1] + w / 2, -2.2 * gap,
            f"{keep * 100:.0f}% of patients remain in their matched cluster",
            ha="center", va="top", fontsize=7.5, color="0.25")

    ax.set_xlim(xs[0] - 0.62, xs[2] + w + 0.62)
    ax.set_ylim(-4.6 * gap, H + 7.2 * gap)
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.12)
    fig.suptitle(f"Clustering shift under CRMO ({explainer}, k={shift_k})",
                 fontsize=9.5, y=0.97)
    handles = [plt.Line2D([], [], marker="s", ls="", color=POINT_COLS[c % 10],
                          label=f"input cluster {c}") for c in range(shift_k)]
    fig.legend(handles=handles, ncol=min(shift_k, 5), loc="lower center",
               bbox_to_anchor=(0.5, 0.005), columnspacing=1.2, handletextpad=0.4)
    save(fig, "mimic_cluster_shift_before_after_crmo", out_dir)


# =============================================================================
# Main
# =============================================================================

print(f"[data] seed={seed}, explainer={explainer}, "
      f"CRMO (lambda_s, lambda_r)=({lambda_s:g}, {lambda_r:g})")

# ---- data + feature units ----
X_train, y_train, X_val, y_val, columns = load_mimic()
num_idx, ohe_groups, units, unit_names = build_feature_units(
    columns, ORIG_COLUMNS)
print(f"[data] {len(X_train)} train / {len(X_val)} val rows, "
      f"{len(columns)} features "
      f"({len(num_idx)} numeric/binary, {len(ohe_groups)} OHE groups)")
if n_train and n_train < len(X_train):
    Xs, _, ys, _ = train_test_split(_np(X_train), _np(y_train),
                                    train_size=n_train,
                                    random_state=seed,
                                    stratify=_np(y_train))
    X_tr, y_tr = torch.tensor(Xs), torch.tensor(ys)
    print(f"[data] stratified CRMO/pretraining subsample: {len(X_tr)} rows")
else:
    X_tr, y_tr = X_train, y_train

# ---- models: `before` is a frozen copy made BEFORE CRMO mutates the net ----
pretrained, criterion, optimizer, acc_pre = pretrain_classifier(
    X_tr, y_tr, X_val, y_val, pretrain_epochs, batch,
    lr, seed)
before = copy.deepcopy(pretrained)
before.eval()
after = crmo_finetune(pretrained, optimizer, criterion, X_tr, y_tr,
                      num_idx, ohe_groups)
acc_b = val_accuracy(before, X_val, y_val)
acc_a = val_accuracy(after, X_val, y_val)
print(f"[models] val acc: pretrain best {acc_pre:.4f} | "
      f"before {acc_b:.4f} | after CRMO {acc_a:.4f}")

explain_b = make_explainer_fn(explainer, before, seed)
explain_a = make_explainer_fn(explainer, after, seed)

# ---- explanations + common scale z_E (from the BEFORE model, as in tabular.py) ----
n_eval = min(n_eval, len(X_val))
X_eval, y_eval = X_val[:n_eval], y_val[:n_eval]
E_b = explain_b(X_eval)
E_a = explain_a(X_eval)
maxv_b = compute_maxv(E_b)
maxv_a = compute_maxv(E_a)
print(f"[metrics] z_E (0.95-quantile of pairwise ||E|| distances): "
      f"before {maxv_b:.4f}, after {maxv_a:.4f}")

# ---- pipeline metrics (before / after) ----
Sb = stability_grid(X_eval, E_b, min_k, max_k, seed)
Sa = stability_grid(X_eval, E_a, min_k, max_k, seed)
Rb = robustness_mirror(X_eval, before, explain_b, E_b, num_idx, ohe_groups,
                       maxv_b, rob_m, rob_k, delta, seed)
Ra = robustness_mirror(X_eval, after, explain_a, E_a, num_idx, ohe_groups,
                       maxv_b, rob_m, rob_k, delta, seed,
                       fixed_mask=Rb["mask"])
print(f"[metrics] fStab  before {Sb.max():.4f} -> after {Sa.max():.4f}")
print(f"[metrics] fRobu  before {Rb['robustness']:.4f} -> "
      f"after {Ra.get('robustness_fixed', float('nan')):.4f} (fixed mask); "
      f"valid rate {Rb['valid_rate']:.3f} -> {Ra['valid_rate']:.3f}")

qb = evaluate_exp_quality(X_eval, before, explainer, num_idx,
                              ohe_groups, noise_std=delta,
                              subset_n=quality_subset, n_perturb=100,
                              n_subsets=50, seed=seed)
qa = evaluate_exp_quality(X_eval, after, explainer, num_idx,
                              ohe_groups, noise_std=delta,
                              subset_n=quality_subset, n_perturb=100,
                              n_subsets=50, seed=seed)

report = pd.DataFrame([
    {"stage": "before", "Val Acc": acc_b, "fStab": float(Sb.max()),
     "fRobu": Rb["robustness"], "fRobu (fixed mask)": Rb["robustness"],
     "valid rate": Rb["valid_rate"], "z_E": maxv_b, **qb},
    {"stage": "after", "Val Acc": acc_a, "fStab": float(Sa.max()),
     "fRobu": Ra["robustness"],
     "fRobu (fixed mask)": Ra.get("robustness_fixed", float("nan")),
     "valid rate": Ra["valid_rate"], "z_E": maxv_a, **qa},
])
print("\n=== MIMIC before/after CRMO summary ===")
print(report.round(4).to_string(index=False))
report.round(4).to_csv(
    os.path.join(out_dir, f"mimic_summary_{explainer}.csv"),
    index=False)

# ---- figures ----
if stage in ("clouds", "all"):
    rs = np.random.RandomState(seed + 1)
    sub = rs.choice(len(X_eval), size=min(n_cloud, len(X_eval)),
                    replace=False)
    sub_t = torch.from_numpy(sub)
    X_sub, y_sub = X_eval[sub_t], y_eval[sub_t].reshape(-1)
    if color_by == "cluster":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            color_labels = KMeans(n_clusters=n_clusters, n_init=10,
                                  random_state=seed).fit_predict(_np(X_sub))
    else:
        color_labels = _np(y_sub).astype(int)

    g = torch.Generator().manual_seed(seed + 1)
    pert = sample_perturbations(X_sub, k_cloud, num_idx, ohe_groups,
                                noise_std=delta, g=g)
    X_pert_all = (X_sub.unsqueeze(1) - pert).reshape(-1, X_eval.shape[1])
    with torch.no_grad():
        cls_orig = _predict_classes(before(X_sub))
        cls_b = _predict_classes(before(X_pert_all))
        cls_a = _predict_classes(after(X_pert_all))
    mask = cls_b == cls_orig.repeat_interleave(k_cloud)
    if not mask.any():
        print("[clouds] no prediction-preserving perturbations -- "
              "increase --delta or skip this stage")
    else:
        flip_a = float((cls_a != cls_orig.repeat_interleave(k_cloud))
                       .float().mean())
        print(f"[clouds] prediction-preserving (natural model): "
              f"{mask.float().mean() * 100:.1f}%; flips under the CRMO "
              f"model: {flip_a * 100:.1f}%")
        rows = torch.nonzero(mask, as_tuple=True)[0] // k_cloud
        E_sb, E_spb = explain_b(X_sub), explain_b(X_pert_all[mask])
        E_sa, E_spa = explain_a(X_sub), explain_a(X_pert_all[mask])
        fig_clouds(E_sb, E_spb, E_sa, E_spa, rows, color_labels, maxv_b, out_dir)

if stage in ("stab", "all"):
    fig_stability_grids(Sb, Sa, min_k, max_k, out_dir)

if stage in ("features", "all"):
    fig_feature_attributions(before, E_b, E_a, X_eval, units, unit_names, out_dir, top_k)

if stage in ("shift", "all"):
    fig_cluster_shift(X_eval, E_b, E_a, out_dir)

