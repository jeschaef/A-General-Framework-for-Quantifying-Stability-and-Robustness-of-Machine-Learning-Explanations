#!/usr/bin/env python3
"""
benchmark_adult_cf.py — Adult (OpenXAI): DiCE counterfactual explainers scored
with the framework's f̂Stab / f̂Robu estimators and reported alongside the
attribution explainers.

CF generation (established library: DiCE, microsoft/dice-ml):
    genetic      Wachter-style genetic optimizer
    kdtree       KD-tree interpolator
    protoengine  prototype-based engine
Each CF explainer maps an instance to E(x) = x_CF (its counterfactual, same
feature space; --cf-repr delta uses x - x_CF instead).

f̂Stab — existing protocol (stability.py / tabular.py):
    KMeans partitions of X and of the explanation matrix E on the cluster-count
    grid k in [2, 10] (random_state=seed); ARI/AMI/V compared on the full
    (k1, k2) grid; reported as the grid maximum, i.e. exactly
    stability.stability(X, E, KMeans, min_k, max_k, seed).max().

f̂Robu — existing protocol (robustness.py / tabular.py):
    m instances, k prediction-preserving Gaussian perturbations each
    (std = delta * feature std via tabular_metrics.sample_perturbations),
    f̂Robu = mean(1 - ||E(x) - E(x')||_2 / z_E), z_E = 0.95-quantile of the
    pairwise explanation distances (compute_maxv). Attribution explainers call
    robustness.robustness_torch directly; CF explainers use a local mirror of
    the same estimator whose explanation batch is a DiCE query (failed CFs are
    dropped from the average, as in the image benchmark).

Model: a small 2-logit ANN trained on the OpenXAI Adult train split in the
exact feature space DiCE feeds the model (verified by a CF-validity probe;
--space raw skips the probe). The OpenXAI pretrained Adult models output a
single sigmoid probability, which DiCE's pytorch backend cannot consume.

Requires:  pip install dice-ml     (DiCE >= 0.10; genetic / kdtree / protoengine)

Examples:
    python benchmark_adult_cf.py --fast
    python benchmark_adult_cf.py                          # full protocol
    python benchmark_adult_cf.py --methods genetic protoengine --skip-attr
    python benchmark_adult_cf.py --cf-repr delta --cf-rob-m 64 --cf-rob-k 100

Outputs (results/): Adult_CF_table.csv, Adult_CF_table_rounded.csv,
Adult_CF_stab_robu.png.  Cached matrices under cache/.
"""
from __future__ import annotations

import importlib.util
import os
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             homogeneity_completeness_v_measure)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from tqdm import tqdm

from crmo import _predict_classes, make_explainer
from robustness import robustness_torch
from tabular_metrics import _attribution_matrix, sample_perturbations

# =============================================================================
# Configuration / imports
# =============================================================================

seed = 42
redo = False

n_eval = 10000 # test instances used for the explanation matrices / fStab
epochs = 60

torch.set_default_dtype(torch.float32)  # DiCE's pytorch backend is float32
torch.manual_seed(seed)
np.random.seed(seed)
os.makedirs("cache", exist_ok=True)

# Stability
min_k = 2
max_k = 10

# Robustness
delta=0.2
rob_m=64
rob_k=100
cf_rob_m=64  # 32
cf_rob_k=100 # 25

# DiCE
cf_chunk=64 # queries per DiCE call
space="auto" # feature space for DiCE's model interface (auto = probe)
total_cfs=1


ATTR_EXPLAINERS = ["grad", "ixg", "smoothgrad", "smoothgrad_sq", "ig", "gradshap"]
CF_METHODS = ["genetic", "kdtree", "protoengine"]


def _import_openxai_dataloader():
    """Load the vendored OpenXAI dataloader by file path (bypasses the package
    __init__, so captum/lime/shap are not pulled in just for the dataset)."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "OpenXAI", "openxai", "dataloader.py")
    if not os.path.exists(path):
        raise ImportError(f"missing {path}")
    spec = importlib.util.spec_from_file_location("openxai_dataloader", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_oxdl = _import_openxai_dataloader()
ReturnLoaders, OPENXAI_LABELS = _oxdl.ReturnLoaders, _oxdl.labels

try:
    import dice_ml
except ImportError:
    dice_ml = None



# =============================================================================
# Data / model
# =============================================================================

def load_openxai_tables(data_name, download):
    """Download once via OpenXAI's loader and return train/test dataframes."""
    ReturnLoaders(data_name, download=download, batch_size=128)
    train_df = pd.read_csv(os.path.join("data", f"{data_name}_train.csv"))
    test_df = pd.read_csv(os.path.join("data", f"{data_name}_test.csv"))
    for c in train_df.columns:  # OpenXAI ships ordinal-encoded
        if not np.issubdtype(train_df[c].dtype, np.number):  # columns, but stay safe
            cats = pd.unique(pd.concat([train_df[c].astype(str), test_df[c].astype(str)]))
            mapping = {cat: i for i, cat in enumerate(cats)}
            train_df[c] = train_df[c].astype(str).map(mapping).fillna(-1).astype(np.int64)
            test_df[c] = test_df[c].astype(str).map(mapping).fillna(-1).astype(np.int64)
    return train_df, test_df


class AdultANN(nn.Module):
    """2-logit MLP: DiCE's pytorch backend applies softmax over the output dim,
    so the model must return class logits (the OpenXAI pretrained Adult models
    output a single sigmoid probability and are not directly usable)."""

    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x):
        return self.net(x)


def train_ann(Z, y, epochs, seed, lr=1e-3, batch=128):
    """Train the Adult ANN deterministically (best-validation checkpoint)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    idx_tr, idx_val = train_test_split(np.arange(len(Z)), test_size=0.1,
                                       random_state=42, stratify=y)
    Zt, ytr = torch.tensor(Z[idx_tr]), torch.tensor(y[idx_tr]).long()
    Zv, yv = torch.tensor(Z[idx_val]), torch.tensor(y[idx_val]).long()
    classes, counts = torch.unique(ytr, return_counts=True)
    cnt = {int(c): float(v) for c, v in zip(classes, counts)}
    w = [counts.sum().item() / cnt[int(c)] for c in ytr]  # class-balanced sampling
    loader = DataLoader(TensorDataset(Zt, ytr), batch_size=batch,
                        sampler=WeightedRandomSampler(w, len(w)))
    model = AdultANN(Z.shape[1])
    crit, opt = nn.CrossEntropyLoss(), Adam(model.parameters(), lr=lr)
    best_acc, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = float((_predict_classes(model(Zv)) == yv).float().mean())
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


# =============================================================================
# Existing-protocol estimators
# =============================================================================

def stability_scores(X_np, E_np, min_k, max_k, seed):
    """stability.stability + compute_cvi of the existing protocol: KMeans
    partitions of X and E on the k-grid, ARI/AMI/V on the full (k1, k2) grid,
    aggregated by max (tabular.py reports scores.max())."""
    ks = list(range(min_k, max_k + 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        A = {k: KMeans(k, n_init=10, random_state=seed).fit_predict(X_np) for k in ks}
        B = {k: KMeans(k, n_init=10, random_state=seed).fit_predict(E_np) for k in ks}
    s = np.zeros((3, len(ks), len(ks)))
    for i, k1 in enumerate(ks):
        for j, k2 in enumerate(ks):
            s[0, i, j] = adjusted_rand_score(A[k1], B[k2])
            s[1, i, j] = adjusted_mutual_info_score(A[k1], B[k2])
            s[2, i, j] = homogeneity_completeness_v_measure(A[k1], B[k2])[2]
    return {"fStab": float(s.max()), "fStabMean": float(s.mean()),
            "Stab-ARI": float(s[0].max()), "Stab-AMI": float(s[1].max()),
            "Stab-V": float(s[2].max()), "n_stab": int(len(X_np))}


def compute_maxv_cf(E_t):
    """crmo.compute_maxv on a matrix that may contain NaN rows (failed CFs)."""
    ok = torch.isfinite(E_t).all(dim=1)
    A = E_t[ok]
    pdm = torch.cdist(A, A, p=2)
    iu = torch.triu_indices(len(A), len(A), offset=1)
    return float(pdm[iu[0], iu[1]].quantile(0.95).clamp_min(1e-12))


def robustness_cf(X_all, predict_fn, explain_batch, maxv, delta, k, m, seed):
    """robustness.robustness_torch with a non-differentiable explanation batch
    (DiCE CFs). Identical sampling (RandomState(seed), torch.Generator(seed),
    sample_perturbations, prediction-preserving filter); NaN CFs (failed CF
    optimizations) are dropped from the average like the image benchmark."""
    rs, g = np.random.RandomState(seed), torch.Generator().manual_seed(seed)
    f = X_all.shape[1]
    idx = torch.from_numpy(rs.randint(0, len(X_all), size=m))
    pert = sample_perturbations(X_all[idx], k, list(range(f)), [], noise_std=delta, g=g)
    X_pert_all = (X_all[idx].unsqueeze(1) - pert).reshape(-1, f)
    cls_orig = predict_fn(X_all[idx].numpy())
    cls_pert = predict_fn(X_pert_all.numpy())
    q_mask = cls_pert == cls_orig.repeat_interleave(k)
    E_X = explain_batch(X_all[idx].numpy(), desc="fRobu: CF(x)")
    E_pert = explain_batch(X_pert_all[q_mask].numpy(), desc="fRobu: CF(x')")
    sel_rows = torch.nonzero(q_mask, as_tuple=True)[0] // k  # flat (m*k) index -> base-instance row
    d = np.linalg.norm(E_X[sel_rows.numpy()] - E_pert, axis=-1)  # L2, like _euclidean
    ok = np.isfinite(d)
    return {"fRobu": float((1.0 - d[ok] / maxv).mean()) if ok.any() else float("nan"),
            "rob_valid_rate": float(q_mask.float().mean()),
            "n_rob": int(ok.sum())}


# =============================================================================
# DiCE plumbing
# =============================================================================

def generate_cfs(exp, qdf, total_cfs=1):
    """generate_counterfactuals across DiCE versions (verbose kwarg optional)."""
    try:
        return exp.generate_counterfactuals(qdf, total_CFs=total_cfs,
                                            desired_class="opposite", verbose=False)
    except TypeError:
        return exp.generate_counterfactuals(qdf, total_CFs=total_cfs,
                                            desired_class="opposite")


def extract_cf_matrix(cf_exp, n, features):
    """First CF per query, in DiCE's data space; NaN where no CF was found."""
    C = np.full((n, len(features)), np.nan)
    ex_list = getattr(cf_exp, "cf_examples_list", None)
    if ex_list is None:
        raise RuntimeError("unsupported DiCE result object (no cf_examples_list)")
    for i, ex in enumerate(ex_list[:n]):
        cdf = getattr(ex, "final_cfs_df", None)
        if cdf is None or len(cdf) == 0:
            cdf = getattr(ex, "final_cfs_df_sparse", None)
        if cdf is None or len(cdf) == 0:
            continue
        C[i] = cdf.iloc[0][list(features)].to_numpy(np.float64)
    return C


def generate_cf_matrix(exp, X, features, total_cfs, chunk, desc,
                       cache_path=None, redo=False):
    if cache_path and os.path.exists(cache_path) and not redo:
        return np.load(cache_path)
    C = np.full((len(X), len(features)), np.nan)
    for s in tqdm(range(0, len(X), chunk), desc=desc):
        qdf = pd.DataFrame(X[s:s + chunk], columns=features)
        try:
            cfs = generate_cfs(exp, qdf, total_cfs)
            C[s:s + chunk] = extract_cf_matrix(cfs, len(qdf), features)
        except Exception as e:
            print(f"\n[{desc}] chunk {s}:{s + chunk} failed: {e}")
    if cache_path:
        np.save(cache_path, C)
    return C


def make_cf_explain_batch(exp, features, total_cfs, chunk, cf_repr):
    """Explanation batch for the fRobu mirror: DiCE CFs for arbitrary rows."""

    def explain_batch(arr, desc="CFs"):
        C = generate_cf_matrix(exp, arr, features, total_cfs, chunk, desc)
        return (C - arr) if cf_repr == "delta" else C

    return explain_batch


def _apply_df_transform(fn, arr, features, outcome):
    df = pd.DataFrame(arr, columns=features)
    df[outcome] = 0
    try:
        out = fn(df)
    except Exception:
        return arr.astype(np.float32)
    if isinstance(out, pd.DataFrame):
        out = out[features]
    return np.asarray(out, dtype=np.float32)


def cf_flip_rate(exp, qdf, features, to_model):
    try:
        cfs = generate_cfs(exp, qdf, total_cfs=1)
    except Exception as e:
        print(f"[space] probe generation failed: {e}")
        return 0.0
    C = extract_cf_matrix(cfs, len(qdf), features)
    ok = np.isfinite(C).all(1)
    if not ok.any():
        return 0.0
    base = _predict_classes(torch.tensor(to_model(qdf.to_numpy(np.float32)[ok])))
    flip = _predict_classes(torch.tensor(to_model(C[ok])))
    return float((flip != base).float().mean())


def resolve_space(d, model_factory, dice_cls, method, train_df, test_df,
                  features, outcome, y_train):
    """Determine the feature space in which DiCE feeds our model, train the ANN
    there, and return a predict_fn operating on the raw OpenXAI matrices
    (DiCE returns CFs in the data space, so every model call goes through
    to_model_input). A small CF-validity probe rejects mismatched spaces."""
    raw_tr = train_df[features].to_numpy(np.float32)
    raw_te = test_df[features].to_numpy(np.float32)[:n_eval]
    cands = [("raw", raw_tr, lambda a: a.astype(np.float32))]
    tr, data_df = getattr(d, "transformer", None), getattr(d, "data_df", None)
    if (tr is not None and hasattr(tr, "transform") and isinstance(data_df, pd.DataFrame)
            and set(features).issubset(data_df.columns)
            and not np.allclose(data_df[features].to_numpy(np.float32), raw_tr, atol=1e-6)):
        Z = data_df[features].to_numpy(np.float32)
        cands.append(("d.data_df+transformer", Z,
                      lambda a: tr.transform(a).astype(np.float32)))
    nd = getattr(d, "normalize_data", None)
    if callable(nd):
        cands.append(("d.normalize_data", _apply_df_transform(nd, raw_tr, features, outcome),
                      lambda a: _apply_df_transform(nd, a, features, outcome)))

    rs = np.random.RandomState(seed)
    probe = pd.DataFrame(raw_te[rs.choice(len(raw_te), 12, replace=False)], columns=features)
    for name, Z, to_model in cands:
        model = train_ann(Z, y_train, epochs, seed)
        try:
            exp = dice_cls(d, model_factory(model), method=method)
        except Exception as e:
            print(f"[space] {name}: DiCE init failed ({e})")
            continue
        flip = cf_flip_rate(exp, probe, features, to_model)
        print(f"[space] candidate '{name}': CF flip-rate {flip:.2f}")
        if flip >= 0.7:
            print(f"[space] using '{name}' (ANN trained in DiCE's model-input space)")
            predict_fn = lambda arr, tm=to_model: _predict_classes(
                torch.tensor(tm(np.asarray(arr, np.float32))))
            return predict_fn, to_model, model_factory(model)
        print(f"[space] candidate '{name}' rejected (space mismatch)")
    print("[space] WARNING: no candidate passed the probe -- using 'raw'; "
          "CF-based fStab/fRobu may be unreliable.")
    model = train_ann(raw_tr, y_train, epochs, seed)
    return (lambda arr: _predict_classes(torch.tensor(np.asarray(arr, np.float32)))), \
        (lambda a: a.astype(np.float32)), model_factory(model)


# =============================================================================
# Reporting
# =============================================================================

def plot_and_save(df, out_dir):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print("plot skipped:", e)
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, col, title in zip(axes, ["fStab", "fRobu"],
                              ["fStab (cluster agreement)", "fRobu (prediction-preserving perturbations)"]):
        vals = pd.to_numeric(df[col], errors="coerce")
        ax.barh(range(len(vals)), vals.to_numpy(),
                color=["tab:blue" if f == "attribution" else "tab:orange"
                       for f in df["family"]])
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(df.index)
        ax.invert_yaxis()
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "Adult_CF_stab_robu.png"), dpi=150)


######################################################

data = "adult"
outcome = OPENXAI_LABELS.get(data, "income")
print(f"Loading OpenXAI dataset '{data}' (outcome: {outcome}) ...")
train_df, test_df = load_openxai_tables(data, False) # Set to true for first time
features = [c for c in train_df.columns if c != outcome]
y_train = train_df[outcome].to_numpy().astype(np.int64)
y_eval = test_df[outcome].to_numpy().astype(np.int64)
n_eval = min(n_eval, len(test_df))
print(f"{len(train_df)} train / {len(test_df)} test rows, "
      f"{len(features)} features: {features}")

rows = []

# ------------- attribution family ----

Z_raw = train_df[features].to_numpy(np.float32)
model_attr = train_ann(Z_raw, y_train, epochs, seed)
X_eval = torch.tensor(test_df[features].to_numpy(np.float32)[:n_eval])
with torch.no_grad():
    acc = float((_predict_classes(model_attr(X_eval))
                 == torch.tensor(y_eval[:n_eval])).float().mean())
print(f"[attr] local ANN accuracy on the {n_eval} evaluation rows: {acc:.4f}")
num_idx = list(range(len(features)))
for name in ATTR_EXPLAINERS:
    cache_E = os.path.join("cache", f"Adult_E_{name}.npy")
    if os.path.exists(cache_E) and not redo:
        E = np.load(cache_E)
    else:
        torch.manual_seed(seed)  # smoothgrad / gradshap are stochastic
        E = _attribution_matrix(make_explainer(name, model_attr)(X_eval),
                                len(X_eval), len(features)).detach().numpy()
        np.save(cache_E, E)
    stab = stability_scores(X_eval.numpy(),#.astype(np.float64),
                            E,#.astype(np.float64),
                            min_k, max_k, seed)
    rt = robustness_torch(X_eval, model_attr, name, num_idx, [],
                          explanations=torch.tensor(E), m=rob_m,
                          k=rob_k, delta=delta, seed=seed,
                          details=True)
    rows.append({"explainer": name, "family": "attribution", **stab,
                 "fRobu": rt["robustness"], "rob_valid_rate": rt["valid_rate"],
                 "n_rob": int(len(rt["dist"]))})
    print(f"[{name}] " + "  ".join(f"{k}={v:.4f}" for k, v in rows[-1].items()
                                   if isinstance(v, float)))

# ------------------------- CF family: DiCE genetic / kdtree / proto ----
from dice_ml import Data as DiceData, Dice as DiceCls, Model as DiceModel

# all-continuous declaration: OpenXAI's columns are already ordinal
# encoded + minmax-scaled, so DiCE must not one-hot re-encode them.
d = DiceData(dataframe=train_df, continuous_features=list(features),
             outcome_name=outcome)

def model_factory(mdl):
    try:
        return DiceModel(model=mdl, backend="pytorch", model_type="classifier")
    except Exception:
        return DiceModel(model=mdl, backend="PYT", model_type="classifier")

if space == "raw":
    model = train_ann(train_df[features].to_numpy(np.float32),
                      y_train, epochs, seed)
    predict_fn = lambda arr: _predict_classes(
        torch.tensor(np.asarray(arr, np.float32)))
    dice_model = model_factory(model)
else:
    predict_fn, _, dice_model = resolve_space(
        d, model_factory, DiceCls, CF_METHODS[0], train_df, test_df,
        features, outcome, y_train)

Xe_np = test_df[features].to_numpy(np.float32)[:n_eval]
X_eval_cf = torch.tensor(Xe_np)
print(f"[cf] robustness budget per CF explainer: {cf_rob_m} instances x "
      f"{cf_rob_k} perturbations = {cf_rob_m * cf_rob_k} CF "
      f"optimizations (attribution rows use m={rob_m}, k={rob_k}). "
      f"DiCE is stochastic; scores vary slightly across runs.")

for method in CF_METHODS:
    for cf_repr in ["delta", "cf"]:
        try:
            exp = DiceCls(d, dice_model, method=method)
        except Exception as e:
            print(f"[{method}] DiCE init failed: {e}")
            continue
        cache_C = os.path.join("cache", f"Adult_CF_{method}_{cf_repr}.npy")
        C = generate_cf_matrix(exp, Xe_np, features, total_cfs, cf_chunk,
                               f"[{method}] CFs on eval rows", cache_C, redo)
        E = C if cf_repr == "cf" else C - Xe_np
        valid = np.isfinite(E).all(1)
        if valid.sum() < 30:
            print(f"[{method}] only {int(valid.sum())} valid CFs -- skipping")
            continue
        stab = stability_scores(Xe_np[valid].astype(np.float64),
                                E[valid].astype(np.float64),
                                min_k, max_k, seed)
        maxv = compute_maxv_cf(torch.tensor(E))
        expl_batch = make_cf_explain_batch(exp, features, total_cfs, cf_chunk, cf_repr)
        r = robustness_cf(X_eval_cf, predict_fn, expl_batch, maxv, delta,
                          cf_rob_k, cf_rob_m, seed)
        okC = np.isfinite(C).all(1)
        diff = np.abs(C[okC] - Xe_np[okC])
        rows.append({"explainer": f"CF-{method}", "family": "CF (DiCE)", **stab,
                     "fRobu": r["fRobu"], "rob_valid_rate": r["rob_valid_rate"],
                     "n_rob": r["n_rob"],
                     "CF_validity": float(okC.mean()),
                     "CF_sparsity": float((diff > 1e-3).sum(1).mean() / len(features)),
                     "CF_proximity_L1": float(diff.sum(1).mean()),
                     "CF_proximity_L2": float(np.linalg.norm(diff, axis=1).mean())})
        print(f"[{method}] " + "  ".join(f"{k}={v:.4f}" for k, v in rows[-1].items()
                                         if isinstance(v, float)))



cols = ["family", "fStab", "fStabMean", "Stab-ARI", "Stab-AMI", "Stab-V", "fRobu",
        "rob_valid_rate", "n_stab", "n_rob", "CF_validity", "CF_sparsity",
        "CF_proximity_L1", "CF_proximity_L2"]
df = pd.DataFrame(rows).set_index("explainer")
df = df.reindex(columns=[c for c in cols if c in df.columns])
df.to_csv(os.path.join("results", "Adult_CF_table.csv"))
df.round(3).to_csv(os.path.join("results", "Adult_CF_table_rounded.csv"))

print("\n=== Adult: f̂Stab / f̂Robu under the existing protocol "
      "(attribution vs. DiCE CF explainers) ===")
print(df.round(3).to_string())
print("\nProtocol: fStab = stability.stability(X, E, KMeans, min_k, max_k, seed).max() "
      f"(ARI/AMI/V over the full (k1,k2) grid, k in [{min_k}, {max_k}]);")
print("fRobu = robustness_torch estimator: mean(1 - ||E(x)-E(x')||2 / z_E) over "
      f"prediction-preserving Gaussian perturbations (delta={delta}, "
      "z_E = 0.95-quantile of pairwise explanation distances).")
print(f"Attribution rows use (m={rob_m}, k={rob_k}); CF rows use "
      f"(m={cf_rob_m}, k={cf_rob_k}).")
plot_and_save(df, "results")


