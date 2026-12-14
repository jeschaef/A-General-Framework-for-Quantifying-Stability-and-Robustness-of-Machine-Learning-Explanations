#!/usr/bin/env python3
"""
figures.py — publication-quality eye-catcher figures for the paper.

Stage "clouds":
    2-D PCA point clouds of MNIST explanations E(x) (clean) and E(x~)
    (prediction-preserving Gaussian perturbations), shown before and after
    CRMO finetuning in a SHARED embedding space. Shorter arrows / tighter
    overlap after CRMO = higher explanation robustness (fRobu). A third
    panel shows the distribution of relative explanation displacement.

Stage "images":
    Attribution heatmaps for a few test digits: input x, perturbed x~,
    and E(x), E(x~) before vs. after CRMO, one color scale per instance,
    with the raw ||E(x~)-E(x)||_2 annotated per row.

Examples:
    python figures.py --stage all
    python figures.py --stage clouds --explainer smoothgrad --n-cloud 120
    python figures.py --stage images --classes 3 7 1 --epochs 3

The CRMO-finetuned model is cached to cache/crmo_mnist_<explainer>.pt
(delete it, or pass --retrain, to re-run finetuning). Outputs (PNG + PDF)
go to results/figures/.
"""
from __future__ import annotations

import copy
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from tqdm import tqdm

from benchmark_mnist import generate_explanations
from saliency_evaluation import loader
from torchmetrics.functional.image import structural_similarity_index_measure

# =============================================================================
# Global style: serif fonts (LaTeX-like), thin spines, high-DPI output
# =============================================================================
import matplotlib.pyplot as plt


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

SEED = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE_DIR = "cache"
OUT_DIR = os.path.join("results", "figures")

stage="all" # choices=["clouds", "images", "all"]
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
explainer="Grad"

sg_r=0.2
sg_N=50
pert = "Gaussian"
binary_I = False

n=1000
n_cloud=140
k_pert=3 # perturbations per instance
delta=0.2
classes=[3, 7, 1] # digit classes for the heatmap figure
epochs=2 # CRMO finetuning epochs

lambda_s=1.0
lambda_r=1.0
retrain=True

# tab10 class colors, fixed so every figure uses the same palette
CLASS_COLORS = plt.cm.tab10(np.linspace(0, 1, 10))


# =============================================================================
# Data / model loading
# =============================================================================

def load_eval_batch(n=1000, batch_size=256):
    """First n MNIST test images as (X, y) with X in [0,1], shape (n,1,28,28)."""
    torch.manual_seed(SEED)
    _, test_loader = loader.mnist_loaders(batch_size=batch_size, N=1, N_test=n)
    Xs, ys, cnt = [], [], 0
    for X, y in test_loader:
        y = y.long()
        if y.dim() == 2:
            y = y.squeeze(1)
        Xs.append(X)
        ys.append(y)
        cnt += len(X)
        if cnt >= n:
            break
    return torch.cat(Xs)[:n].to(DEVICE), torch.cat(ys)[:n].to(DEVICE)


def load_model(which="natural"):
    """Pretrained MNIST CNN; 'natural' = standard training, 'robust' = Madry."""
    fname = {"natural": "madry_nat_tf_weight.npz",
             "robust": "madry_robust_tf_weight.npz"}[which]
    model = loader.mnist_load_model(os.path.join("saliency_evaluation", "models", fname),
                                    state_dict=True, tf=True).to(DEVICE)
    model.eval()
    return model


# =============================================================================
# Prediction-preserving perturbations (image space)
# =============================================================================

def make_perturbations(model, X, k=3, std=0.10, max_tries=30):
    """
    Prediction-preserving Gaussian perturbations x~ of x (same argmax as x,
    filter evaluated under the *natural* model and kept FIXED so the before /
    after comparison uses identical inputs). Returns (Xp, ok):
    Xp (n, k, 1, 28, 28), ok (n, k) bool.
    """
    torch.manual_seed(SEED)
    n = X.shape[0]
    Xp = torch.zeros(n, k, *X.shape[1:], device=X.device)
    ok = torch.zeros(n, k, dtype=torch.bool, device=X.device)
    with torch.no_grad():
        base = model(X).argmax(dim=1)
    for _ in range(max_tries):
        need = ~ok
        if not need.any():
            break
        cand = (X.unsqueeze(1) + std * torch.randn(n, k, *X.shape[1:],
                                                   device=X.device)).clamp(0.0, 1.0)
        with torch.no_grad():
            pred = model(cand.reshape(-1, *X.shape[1:])).argmax(dim=1).reshape(n, k)
        fill = need & (pred == base.unsqueeze(1))
        Xp[fill] = cand[fill]
        ok |= fill
    return Xp, ok


# =============================================================================
# CRMO finetuning in image space
#   J(theta) = CE + lambda_s * L_stab + lambda_r * L_robu
# (same regularizers as crmo.py, instantiated on MNIST images)
# =============================================================================

def crmo_finetune(model, X, y, explainer="Grad", epochs=2, batch_size=256,
                  lr=1e-5, k=4, delta=0.10, lambda_s=1.0, lambda_r=1.0,
                  m_pairs=64, seed=SEED, verbose=True):
    model = copy.deepcopy(model).to(DEVICE)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    explain = EXPLAINERS[explainer]
    n = len(X)
    rng = np.random.RandomState(seed)
    history = []
    step = 0

    pbar = tqdm(range(epochs), desc=f"CRMO ({explainer})")
    for epoch in pbar:
        perm = torch.from_numpy(rng.permutation(n)).to(DEVICE)
        for start in range(0, n, batch_size):
            bidx = perm[start:start + batch_size]
            Xb, yb = X[bidx], y[bidx]
            Xp, _ = make_perturbations(model, Xb, k=k, std=delta)
            Xp_flat = Xp.reshape(-1, *X.shape[1:])
            nk = Xp.shape[1]

            # prediction-preserving filter under the CURRENT model
            model.eval()
            with torch.no_grad():
                cls_o = model(Xb).argmax(dim=1)
                yp = model(Xp_flat)
                cls_p = yp.argmax(dim=1)
            model.train()
            qmask = (cls_p == cls_o.repeat_interleave(nk)).reshape(-1)

            loss_task = F.cross_entropy(model(Xb), yb)
            spec = EXPLAINERS[explainer]
            E = generate_explanations(explainer, spec, Xb, yb, model, sg_r=sg_r, sg_N=sg_N, binary_I=binary_I)
            # E = explain(model, Xb, create_graph=True)
            E = torch.from_numpy(E).to(DEVICE)

            # L_stab: relative similarity profile of m random pairs
            ii = torch.from_numpy(rng.randint(0, len(bidx), m_pairs)).to(DEVICE)
            jj = torch.from_numpy(rng.randint(0, len(bidx), m_pairs)).to(DEVICE)
            keep = ii != jj
            ii, jj = ii[keep], jj[keep]
            loss_stab = torch.zeros((), device=DEVICE)
            if len(ii) > 0:
                # d_in = (Xb[ii].flatten(1, 2) - Xb[jj].flatten(1, 2)).norm(dim=2).detach()
                # d_in = torch.linalg.norm(d_in).detach()
                d_in = structural_similarity_index_measure(Xb[ii], Xb[jj], reduction="none")
                # d_ex = (E[ii] - E[jj])#.norm(dim=2)
                # d_ex = torch.linalg.norm(d_ex)
                d_ex = structural_similarity_index_measure(E[ii].reshape(-1, 1, 28, 28), E[jj].reshape(-1, 1, 28, 28),
                                                           reduction="none")
                w_D = 1 - d_in / d_in.max().clamp_min(1e-12)
                w_E = 1 - d_ex / d_ex.max().clamp_min(1e-12)
                print(w_D.shape, d_in.shape)
                loss_stab = ((w_E - w_D) ** 2).mean()

            # L_robu: squared explanation distance on valid perturbations
            loss_rob = torch.zeros((), device=DEVICE)
            if qmask.any():
                E_pert = generate_explanations(explainer, spec, Xp_flat[qmask], yp[qmask], model, sg_r=sg_r, sg_N=sg_N, binary_I=binary_I)
                E_pert = torch.from_numpy(E_pert).reshape(-1, 1, 28, 28)
                print(qmask.shape, E_pert.shape, Xp_flat[qmask].shape)
                # E_pert = explain(model, Xp_flat[qmask], create_graph=True)
                E_orig = E[torch.nonzero(qmask, as_tuple=True)[0] // nk]
                print(E_orig.shape, E[qmask].shape)
                # loss_rob = ((E_pert - E_orig) ** 2).mean()
                loss_rob = (())

            J = loss_task + lambda_s * loss_stab + lambda_r * loss_rob
            opt.zero_grad()
            J.backward()
            opt.step()

            with torch.no_grad():
                acc = float((model(Xb).argmax(1) == yb).float().mean())
            history.append({"J": float(J), "task": float(loss_task),
                            "stab": float(loss_stab), "rob": float(loss_rob),
                            "acc": acc})
            if step % 10 == 0 and verbose:
                pbar.set_postfix(J=f"{float(J):.4f}", task=f"{float(loss_task):.4f}",
                                 stab=f"{float(loss_stab):.4f}",
                                 rob=f"{float(loss_rob):.4f}", acc=f"{acc:.3f}")
            step += 1
        pbar.update()

    model.eval()
    return model, history


def load_or_finetune(before_model, X, y, explainer, epochs, retrain=False):
    path = os.path.join(CACHE_DIR, f"crmo_mnist_{explainer}.pt")
    if os.path.exists(path) and not retrain:
        after = load_model("natural")
        after.load_state_dict(torch.load(path, map_location=DEVICE))
        after.eval()
        print(f"[crmo] loaded cached finetuned model: {path}")
        return after
    after, hist = crmo_finetune(before_model, X, y, explainer=explainer, epochs=epochs)
    acc = float(np.mean([h["acc"] for h in hist[-20:]]))
    print(f"[crmo] finetuning done (last-20-step batch acc: {acc:.4f})")
    os.makedirs(CACHE_DIR, exist_ok=True)
    torch.save(after.state_dict(), path)
    return after


# =============================================================================
# Figure 1: explanation point clouds (clean vs. perturbed, before/after CRMO)
# =============================================================================

def _stratified_subset(y, n_total, rng):
    per_class = max(1, n_total // 10)
    idx = []
    for c in range(10):
        cand = np.nonzero(y == c)[0]
        idx += list(rng.choice(cand, size=min(per_class, len(cand)), replace=False))
    return np.array(sorted(idx))


def collect_cloud_arrays(model, X, Xp, ok, idx, explainer, spec):
    """Explanations for the subset: base (n,784) and valid perturbed (v,784)."""
    Xs, Ps = X[idx], Xp[idx]
    ok_np = ok[idx].cpu().numpy()
    with torch.no_grad():
        Eb = generate_explanations(explainer, spec, Xs, y, model, sg_r=sg_r, sg_N=sg_N, binary_I=binary_I)
        Eall = generate_explanations(explainer, spec, Ps, y, model, sg_r=sg_r, sg_N=sg_N, binary_I=binary_I)
        # Eb = explain(model, Xs).reshape(len(idx), -1).cpu().numpy()
        # Eall = explain(model, Ps.reshape(-1, *X.shape[1:])).reshape(-1, 784).cpu().numpy()
    return Eb, Eall[ok_np.reshape(-1)], np.repeat(np.arange(len(idx)), ok.shape[1])[ok_np.reshape(-1)]


def fig_point_clouds(before, after, X, y, Xp, ok, explainer="Grad",
                     n_cloud=140, out_dir=OUT_DIR):
    rng = np.random.default_rng(SEED)
    y_np = y.cpu().numpy()
    idx = _stratified_subset(y_np, n_cloud, rng)
    cls = y_np[idx]

    spec = EXPLAINERS[explainer]
    Eb, Epb, rows_b = collect_cloud_arrays(before, X, Xp, ok, idx, explainer, spec)
    Ea, Epa, rows_a = collect_cloud_arrays(after, X, Xp, ok, idx, explainer, spec)

    # ---- shared embedding space (one PCA fit over all four groups) ----
    emb = PCA(n_components=2, random_state=SEED).fit_transform(
        np.vstack([Eb, Epb, Ea, Epa]))
    s = [len(Eb), len(Epb), len(Ea), len(Epa)]
    ebb, epb = emb[:s[0]], emb[s[0]:s[0] + s[1]]
    eab = emb[s[0] + s[1]:s[0] + s[1] + s[2]]
    epa = emb[s[0] + s[1] + s[2]:]

    # ---- scale-free displacement: ||E(x~)-E(x)|| / mean random-pair dist ----
    a = rng.integers(0, len(Eb), 800)
    b = rng.integers(0, len(Eb), 800)
    keep = a != b
    scale = float(np.linalg.norm(Eb[a[keep]] - Eb[b[keep]], axis=1).mean())
    disp_b = np.linalg.norm(Epb - Eb[rows_b], axis=1) / scale
    disp_a = np.linalg.norm(Epa - Ea[rows_a], axis=1) / scale
    print(f"[clouds] relative displacement  before: {disp_b.mean():.3f}  "
          f"after: {disp_a.mean():.3f}  "
          f"({100 * (1 - disp_a.mean() / disp_b.mean()):.1f}% reduction)")

    # ---- layout: two cloud panels + displacement histogram ----
    fig = plt.figure(figsize=(7.0, 2.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.72], wspace=0.30,
                          left=0.06, right=0.985, top=0.86, bottom=0.20)
    panels = [(ebb, epb, rows_b, disp_b, "Before CRMO"),
              (eab, epa, rows_a, disp_a, "After CRMO")]

    for col, (eb, ep, rows, disp, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        for c in range(10):
            m = cls == c
            ax.scatter(*eb[m].T, s=26, c=[CLASS_COLORS[c]], alpha=0.85,
                       linewidths=0.4, edgecolors="white", zorder=3)
            ax.scatter(*ep[rows[cls == c]].T, s=13, c=[CLASS_COLORS[c]],
                       alpha=0.30, linewidths=0, zorder=2)
        for p in range(len(ep)):  # displacement arrows base -> perturbed
            ax.annotate("", xy=ep[p], xytext=eb[rows[p]], zorder=1,
                        arrowprops=dict(arrowstyle="-|>", mutation_scale=5,
                                        lw=0.6, color="0.45", alpha=0.45))
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        if col == 0:
            ax.set_xlabel("PC 1")
            ax.set_ylabel("PC 2")
            ax.scatter([], [], s=26, c="0.3", label=r"$x$ (clean)")
            ax.scatter([], [], s=20, c="0.7", label=r"$\tilde{x}$ (perturbed)")
            ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.2)
        ax.text(0.98, 0.03, f"$\\langle\\|\\Delta E\\|\\rangle$ = {disp.mean():.2f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
                color="0.25",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.8", lw=0.5))

    axh = fig.add_subplot(gs[0, 2])
    bins = np.linspace(0, max(disp_b.max(), disp_a.max()) * 1.02, 28)
    axh.hist(disp_b, bins=bins, density=True, color="0.55", alpha=0.65,
             label="Before")
    axh.hist(disp_a, bins=bins, density=True, color=CLASS_COLORS[0], alpha=0.65,
             label="After")
    axh.set_xlabel(r"relative displacement  $\|E(\tilde{x})-E(x)\| \, /\, \bar{d}_{rand}$")
    axh.set_ylabel("density")
    axh.legend(loc="upper right")
    axh.text(0.97, 0.92, f"$-{100 * (1 - disp_a.mean() / disp_b.mean()):.0f}\\%$",
             transform=axh.transAxes, ha="right", va="top", fontsize=10,
             color=CLASS_COLORS[0], fontweight="bold")

    handles = [plt.Line2D([], [], marker="o", ls="", color=CLASS_COLORS[c],
                          label=str(c)) for c in range(10)]
    fig.legend(handles=handles, ncol=10, loc="lower center",
               bbox_to_anchor=(0.44, -0.005), columnspacing=1.0,
               handletextpad=0.15, title="class", title_fontsize=7)

    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"mnist_pointclouds_before_after_crmo.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"[clouds] wrote {path}")
    plt.close(fig)


# =============================================================================
# Figure 2: attribution heatmaps before / after CRMO
# =============================================================================

def fig_image_heatmaps(before, after, X, y, Xp, ok, explainer="Grad",
                       classes=(3, 7, 1), out_dir=OUT_DIR):
    y_np = y.cpu().numpy()
    sel = []
    for c in classes:
        cand = np.nonzero(y_np == c)[0]
        if len(cand) == 0:
            print(f"[images] class {c} not present in batch -- skipping")
            continue
        sel.append(int(cand[0]))
    if not sel:
        print("[images] nothing to plot")
        return

    spec = EXPLAINERS[explainer]
    def E_of(model, imgs):
        with torch.no_grad():
            return generate_explanations(explainer, spec, imgs, y, model, sg_r=sg_r, sg_N=sg_N, binary_I=binary_I)


    rows = len(sel)
    fig = plt.figure(figsize=(7.0, 1.55 * rows + 0.75))
    gs = fig.add_gridspec(rows, 7, width_ratios=[1] * 6 + [0.10],
                          wspace=0.06, hspace=0.28,
                          left=0.075, right=0.90, top=0.78, bottom=0.10)
    cax = fig.add_subplot(gs[:, 6])
    axes = [[fig.add_subplot(gs[r, c]) for c in range(6)] for r in range(rows)]

    col_titles = [r"$x$", r"$\tilde{x}$", r"$E(x)$", r"$E(\tilde{x})$",
                  r"$E(x)$", r"$E(\tilde{x})$"]
    for c, t in enumerate(col_titles):
        axes[0][c].set_title(t, pad=4)
    for x0, span, lab in ((0, 2, "input"), (2, 2, "Before CRMO"),
                          (4, 2, "After CRMO")):
        axes[0][x0].annotate(lab, xy=(0.5, 1.55), xycoords="axes fraction",
                             ha="center", fontsize=9.5, fontweight="bold",
                             annotation_clip=False)

    for r, i in enumerate(sel):
        xp = Xp[i, int(np.argmax(ok[i].cpu().numpy())):int(np.argmax(ok[i].cpu().numpy())) + 1]
        Eb, Epb = E_of(before, X[i:i + 1])[0], E_of(before, xp)[0]
        Ea, Epa = E_of(after, X[i:i + 1])[0], E_of(after, xp)[0]
        db = float(np.linalg.norm(Epb - Eb))
        da = float(np.linalg.norm(Epa - Ea))

        v = max(np.abs([Eb, Epb, Ea, Epa]).max(), 1e-12)  # one scale per row
        norm = plt.Normalize(vmin=-v, vmax=v)
        panels = [(X[i, 0].cpu(), "gray", None), (xp[0, 0].cpu(), "gray", None),
                  (Eb.reshape(28, 28), "RdBu_r", norm),
                  (Epb.reshape(28, 28), "RdBu_r", norm),
                  (Ea.reshape(28, 28), "RdBu_r", norm),
                  (Epa.reshape(28, 28), "RdBu_r", norm)]
        for c, (img, cmap, nrm) in enumerate(panels):
            ax = axes[r][c]
            ax.imshow(img, cmap=cmap, norm=nrm, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.5)
                sp.set_color("0.75")
            if c == 0:
                ax.set_ylabel(f"'{classes[r]}'", rotation=0, ha="right",
                              va="center", fontsize=9)
        drop = f" ({100 * (1 - da / db):.0f}% $\\downarrow$)" if db > 1e-12 else ""
        axes[r][0].annotate(
            rf"$\|E(\tilde{{x}})-E(x)\|_2$: {db:.2f} $\to$ {da:.2f}{drop}",
            xy=(0.0, -0.22), xycoords="axes fraction", fontsize=7.5, color="0.25")

    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(vmin=-1, vmax=1))
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([-1, 0, 1])
    cb.set_ticklabels([r"$-v$", "0", r"$+v$"])
    cb.ax.tick_params(labelsize=7)
    cb.set_label("attribution", fontsize=7.5)

    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"mnist_explanations_before_after_crmo.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"[images] wrote {path}")
    plt.close(fig)


# =============================================================================
# Main
# =============================================================================



torch.manual_seed(SEED)
np.random.seed(SEED)
print(f"[data] device: {DEVICE}")

X, y = load_eval_batch(n=n)
before = load_model("natural")
after = load_or_finetune(before, X, y, explainer, epochs, retrain=retrain)

with torch.no_grad():
    for name, m in (("before", before), ("after", after)):
        acc = float((m(X).argmax(1) == y).float().mean())
        print(f"[data] {name} model accuracy on the {n} samples: {acc:.4f}")

# perturbations are filtered under the NATURAL model and kept fixed, so
# before/after use identical inputs (a fair comparison)
Xp, ok = make_perturbations(before, X, k=k_pert, std=delta)
print(f"[data] prediction-preserving perturbations kept: "
      f"{ok.float().mean().item() * 100:.1f}%")

if stage in ("clouds", "all"):
    fig_point_clouds(before, after, X, y, Xp, ok, explainer=explainer, n_cloud=n_cloud)
if stage in ("images", "all"):
    fig_image_heatmaps(before, after, X, y, Xp, ok, explainer=explainer,
                       classes=tuple(classes))
