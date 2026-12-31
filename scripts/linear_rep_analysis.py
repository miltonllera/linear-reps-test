"""Linear representation diagnostics (arXiv:2610.22655) and per-shape conditioned PCA plots.

Implements:
1. Spectral concentration (D2): PCA explained variance, effective rank, participation ratio,
   and forward linear probe R^2 / accuracy as a function of top-k PCs.
2. Reverse predictivity (D1): Linear R^2_rev predicting PCA coordinates from generative
   factors (with cyclic sin/cos encoding), both per-PC and variance-weighted total, plus an
   additive vs. shape-interaction comparison (geometric counterpart to mixed_effects.py).
3. OOD generalization (D3): When --filter_expr is provided, PCA and linear probes are fit on
   the train split only and evaluated on the held-out split (forward score, reverse R^2_rev,
   and subspace reconstruction error).
4. Per-shape conditioned PCA visualizations: Marginalized centroids per (shape, factor_value)
   plotted in both (a) local per-shape PCA and (b) shared global factor-aligned PCs, plus a
   cross-shape subspace alignment heatmap (projection overlap in [0, 1]).
5. Optional --random_init flag to run the same HuggingFace vision backbone with random
   weights as the paper's random-kernel control.
"""

from __future__ import annotations

import csv
import logging
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, Subset
from transformers import AutoConfig, AutoImageProcessor, AutoModel

from scripts.common import (
    DATASETS,
    HFVisionEmbedder,
    get_device,
    load_dataset,
    load_or_compute_embeddings,
)

logging.basicConfig(level=logging.INFO)
_logger = logging.getLogger(__name__)

CATEGORICAL_FACTORS = {"shape", "object"}
CYCLIC_RADIANS_FACTORS = {"rotation_y"}
CYCLIC_UNIT_FACTORS = {"color_hue", "wall_color_hue", "floor_color_hue"}
CYCLIC_AUTO_FACTORS = {"angle"}
ALL_CYCLIC_FACTORS = (
    CYCLIC_RADIANS_FACTORS | CYCLIC_UNIT_FACTORS | CYCLIC_AUTO_FACTORS
)


class RandomInitHFVisionEmbedder(HFVisionEmbedder):
    """Same architecture as HFVisionEmbedder, initialized with random weights."""

    def __init__(self, model_id: str, device, seed: int = 42):
        import torch

        torch.manual_seed(seed)
        self.processor = AutoImageProcessor.from_pretrained(model_id, use_fast=True)
        config = AutoConfig.from_pretrained(model_id)
        self.model = AutoModel.from_config(config).to(device)
        self.model.eval()
        self.device = device


def _try_write_image(fig: go.Figure, path: Path, width: int = 1200, height: int = 800) -> None:
    try:
        fig.write_image(str(path), width=width, height=height)
    except Exception as exc:
        _logger.warning(f"Could not export static image {path.name}: {exc}")


def _infer_angles(vals: np.ndarray, factor_name: str) -> np.ndarray:
    if factor_name in CYCLIC_RADIANS_FACTORS:
        return vals
    if factor_name in CYCLIC_UNIT_FACTORS:
        return vals * (2.0 * np.pi)
    # Auto-detect for generic angle columns: radians if span/max exceeds 1.05
    if np.nanmax(np.abs(vals)) > 1.05:
        if np.nanmax(vals) > 2.0 * np.pi + 0.5:
            return np.deg2rad(vals)
        return vals
    return vals * (2.0 * np.pi)


def encode_factor(
    vals: np.ndarray, factor_name: str, all_vals: np.ndarray | None = None
) -> tuple[np.ndarray, str]:
    """Encode a single factor column into a 2D numeric design matrix.

    Returns (encoded_array, kind) where kind in {'categorical', 'cyclic', 'continuous'}.
    """
    ref = all_vals if all_vals is not None else vals
    if factor_name in CATEGORICAL_FACTORS:
        cats = np.sort(np.unique(ref)).reshape(-1, 1)
        enc = OneHotEncoder(categories=[cats.ravel()], sparse_output=False, handle_unknown="ignore")
        enc.fit(cats)
        return enc.transform(vals.reshape(-1, 1)), "categorical"

    if factor_name in ALL_CYCLIC_FACTORS:
        theta = _infer_angles(vals.astype(np.float64), factor_name)
        return np.stack([np.cos(theta), np.sin(theta)], axis=1), "cyclic"

    ref_std = float(np.std(ref))
    ref_mean = float(np.mean(ref))
    if ref_std < 1e-8:
        return np.zeros((len(vals), 1), dtype=np.float64), "continuous"
    return ((vals.astype(np.float64) - ref_mean) / ref_std).reshape(-1, 1), "continuous"


def build_design_matrix(
    factor_values: np.ndarray,
    factor_names: list[str],
    ref_factor_values: np.ndarray | None = None,
    include_interactions_with: str | None = None,
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, str]]]:
    """Build combined encoded design matrix Z and per-factor encodings."""
    ref = ref_factor_values if ref_factor_values is not None else factor_values
    per_factor: dict[str, tuple[np.ndarray, str]] = {}
    blocks = []

    for i, name in enumerate(factor_names):
        if np.std(ref[:, i]) < 1e-8:
            continue
        enc, kind = encode_factor(factor_values[:, i], name, ref[:, i])
        per_factor[name] = (enc, kind)
        blocks.append(enc)

    if include_interactions_with is not None and include_interactions_with in per_factor:
        group_enc, group_kind = per_factor[include_interactions_with]
        if group_kind == "categorical":
            # Add group_onehot x other_factor interaction columns
            for name, (enc, kind) in per_factor.items():
                if name == include_interactions_with:
                    continue
                inter = np.einsum("ni,nj->nij", group_enc, enc).reshape(len(factor_values), -1)
                blocks.append(inter)

    Z = np.concatenate(blocks, axis=1) if blocks else np.zeros((len(factor_values), 0))
    return Z, per_factor


def compute_effective_rank(evr: np.ndarray) -> tuple[float, float]:
    """Return (spectral_entropy_effective_rank, participation_ratio)."""
    p = evr[evr > 1e-12]
    p = p / p.sum()
    entropy_rank = float(np.exp(-np.sum(p * np.log(p))))
    part_ratio = float((evr.sum() ** 2) / np.sum(evr**2)) if np.sum(evr**2) > 0 else 0.0
    return entropy_rank, part_ratio


def _choose_k_values(n_dims: int) -> list[int]:
    candidates = [1, 2, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300]
    ks = [k for k in candidates if k < n_dims]
    ks.append(n_dims)
    return ks


def _score_prediction(y_true: np.ndarray, y_pred: np.ndarray, kind: str) -> float:
    if kind == "categorical":
        return float(accuracy_score(np.argmax(y_true, axis=1), np.argmax(y_pred, axis=1)))
    if y_true.ndim == 2 and y_true.shape[1] > 1:
        # Uniform average R^2 across (cos, sin) components
        return float(r2_score(y_true, y_pred, multioutput="uniform_average"))
    return float(r2_score(y_true.ravel(), y_pred.ravel()))


def compute_forward_vs_k(
    train_proj: np.ndarray,
    val_proj: np.ndarray,
    train_per_factor: dict[str, tuple[np.ndarray, str]],
    val_per_factor: dict[str, tuple[np.ndarray, str]],
    k_values: list[int],
    alpha: float = 1.0,
    ood_proj: np.ndarray | None = None,
    ood_per_factor: dict[str, tuple[np.ndarray, str]] | None = None,
) -> list[dict]:
    """Forward linear probe score (R^2 or accuracy) as a function of top-k PCs."""
    rows = []
    for k in k_values:
        X_tr = train_proj[:, :k]
        X_va = val_proj[:, :k]
        X_oo = ood_proj[:, :k] if ood_proj is not None else None

        for fname, (y_tr, kind) in train_per_factor.items():
            if np.allclose(y_tr, 0.0):
                continue
            y_va, _ = val_per_factor[fname]
            if kind == "categorical":
                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X_tr)
                X_va_s = scaler.transform(X_va)
                clf = LogisticRegression(
                    C=1.0 / max(alpha, 1e-12),
                    solver="lbfgs",
                    max_iter=500,
                )
                y_tr_lbl = np.argmax(y_tr, axis=1)
                y_va_lbl = np.argmax(y_va, axis=1)
                clf.fit(X_tr_s, y_tr_lbl)
                val_score = float(accuracy_score(y_va_lbl, clf.predict(X_va_s)))
                row = {
                    "k": k,
                    "factor": fname,
                    "kind": kind,
                    "id_val_score": val_score,
                    "metric": "accuracy",
                }
                if X_oo is not None and ood_per_factor is not None:
                    y_oo, _ = ood_per_factor[fname]
                    X_oo_s = scaler.transform(X_oo)
                    row["ood_test_score"] = float(
                        accuracy_score(np.argmax(y_oo, axis=1), clf.predict(X_oo_s))
                    )
            else:
                reg = Ridge(alpha=alpha)
                reg.fit(X_tr, y_tr)
                val_score = _score_prediction(y_va, reg.predict(X_va), kind)
                row = {
                    "k": k,
                    "factor": fname,
                    "kind": kind,
                    "id_val_score": val_score,
                    "metric": "r2",
                }
                if X_oo is not None and ood_per_factor is not None:
                    y_oo, _ = ood_per_factor[fname]
                    row["ood_test_score"] = _score_prediction(y_oo, reg.predict(X_oo), kind)
            rows.append(row)
    return rows


def compute_reverse_predictivity(
    Z_train: np.ndarray,
    P_train: np.ndarray,
    Z_val: np.ndarray,
    P_val: np.ndarray,
    explained_var: np.ndarray,
    alpha: float = 1.0,
    Z_ood: np.ndarray | None = None,
    P_ood: np.ndarray | None = None,
) -> dict:
    """Predict PCA coordinates from encoded factors Z -> P."""
    reg = Ridge(alpha=alpha)
    reg.fit(Z_train, P_train)
    pred_val = reg.predict(Z_val)

    # Per-PC R^2_rev on ID val split
    var_val = np.var(P_val, axis=0)
    mse_val = np.mean((P_val - pred_val) ** 2, axis=0)
    per_pc_r2 = np.where(var_val > 1e-12, 1.0 - mse_val / var_val, 0.0)
    per_pc_r2_clipped = np.clip(per_pc_r2, -1.0, 1.0)

    total_var = float(np.sum(var_val))
    total_mse = float(np.sum(mse_val))
    total_r2_val = 1.0 - total_mse / total_var if total_var > 0 else 0.0

    # Cumulative variance-weighted R^2_rev over top-k PCs
    cum_r2_val = []
    for k in range(1, P_val.shape[1] + 1):
        tv = float(np.sum(var_val[:k]))
        tm = float(np.sum(mse_val[:k]))
        cum_r2_val.append(1.0 - tm / tv if tv > 0 else 0.0)

    out = {
        "per_pc_r2_id": per_pc_r2_clipped,
        "total_r2_id": float(total_r2_val),
        "cum_r2_id": np.array(cum_r2_val),
    }

    if Z_ood is not None and P_ood is not None:
        pred_ood = reg.predict(Z_ood)
        var_ood = np.var(P_ood, axis=0)
        mse_ood = np.mean((P_ood - pred_ood) ** 2, axis=0)
        per_pc_ood = np.where(var_ood > 1e-12, 1.0 - mse_ood / var_ood, 0.0)
        total_var_ood = float(np.sum(var_ood))
        total_mse_ood = float(np.sum(mse_ood))
        out["per_pc_r2_ood"] = np.clip(per_pc_ood, -1.0, 1.0)
        out["total_r2_ood"] = float(
            1.0 - total_mse_ood / total_var_ood if total_var_ood > 0 else 0.0
        )

    return out


def compute_per_pc_single_factor_r2(
    P_val: np.ndarray,
    val_per_factor: dict[str, tuple[np.ndarray, str]],
    P_train: np.ndarray,
    train_per_factor: dict[str, tuple[np.ndarray, str]],
    alpha: float = 1.0,
) -> dict[str, np.ndarray]:
    """For each factor, compute R^2 predicting every PC from that factor alone."""
    result: dict[str, np.ndarray] = {}
    var_val = np.var(P_val, axis=0)
    for fname, (y_tr, _) in train_per_factor.items():
        if np.allclose(y_tr, 0.0):
            continue
        y_va, _ = val_per_factor[fname]
        reg = Ridge(alpha=alpha)
        reg.fit(y_tr, P_train)
        pred = reg.predict(y_va)
        mse = np.mean((P_val - pred) ** 2, axis=0)
        r2 = np.where(var_val > 1e-12, 1.0 - mse / var_val, 0.0)
        result[fname] = np.clip(r2, 0.0, 1.0)
    return result


def compute_centroids_by_shape_and_factor(
    embeddings: np.ndarray,
    factor_values: np.ndarray,
    shape_idx: int,
    factor_idx: int,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """For each shape value, return (unique_factor_vals, centroid_embeddings)."""
    shapes = factor_values[:, shape_idx].astype(int)
    fvals = factor_values[:, factor_idx]
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for s in np.sort(np.unique(shapes)):
        s_mask = shapes == s
        u_vals = np.sort(np.unique(fvals[s_mask]))
        centroids = []
        valid_vals = []
        for v in u_vals:
            mask = s_mask & (fvals == v)
            if np.any(mask):
                centroids.append(embeddings[mask].mean(axis=0))
                valid_vals.append(v)
        if len(centroids) >= 2:
            out[int(s)] = (np.array(valid_vals), np.stack(centroids, axis=0))
    return out


def compute_subspace_alignment(
    centroids_by_shape: dict[int, tuple[np.ndarray, np.ndarray]],
    rank: int,
) -> tuple[list[int], np.ndarray]:
    """Pairwise subspace projection overlap in [0, 1] across shapes.

    overlap(i, j) = (1 / r) * || U_i^T U_j ||_F^2, where U_i are the top-r left/right
    singular vectors of the centered centroids for shape i.
    """
    shape_ids = sorted(centroids_by_shape.keys())
    bases = []
    for s in shape_ids:
        _, C = centroids_by_shape[s]
        Cc = C - C.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Cc, full_matrices=False)
        r = min(rank, vt.shape[0])
        bases.append(vt[:r])  # (r, D)

    n = len(shape_ids)
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            r_eff = min(bases[i].shape[0], bases[j].shape[0])
            overlap = np.sum((bases[i] @ bases[j].T) ** 2) / max(1, r_eff)
            mat[i, j] = float(np.clip(overlap, 0.0, 1.0))
    return shape_ids, mat


def make_diagnostics_overview_figure(
    evr: np.ndarray,
    forward_rows: list[dict],
    rev_add: dict,
    rev_inter: dict | None,
    title_prefix: str,
) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "PCA Explained Variance (Scree & Cumulative)",
            "Forward Probe Score vs. Top-k PCs (ID Val)",
            "Per-PC Reverse R²_rev (Top 60 PCs)",
            "Cumulative Variance-Weighted Reverse R²_rev",
        ),
    )

    dims = np.arange(1, len(evr) + 1)
    cum_var = np.cumsum(evr)
    fig.add_trace(go.Bar(x=dims, y=evr, name="Explained Var", opacity=0.6), row=1, col=1)
    fig.add_trace(
        go.Scatter(x=dims, y=cum_var, mode="lines", name="Cumulative Var"), row=1, col=1
    )

    factors = sorted({r["factor"] for r in forward_rows})
    for fname in factors:
        sub = sorted([r for r in forward_rows if r["factor"] == fname], key=lambda x: x["k"])
        fig.add_trace(
            go.Scatter(
                x=[r["k"] for r in sub],
                y=[r["id_val_score"] for r in sub],
                mode="lines+markers",
                name=f"{fname} (ID)",
            ),
            row=1,
            col=2,
        )
        if "ood_test_score" in sub[0]:
            fig.add_trace(
                go.Scatter(
                    x=[r["k"] for r in sub],
                    y=[r["ood_test_score"] for r in sub],
                    mode="lines+markers",
                    line=dict(dash="dash"),
                    name=f"{fname} (OOD)",
                ),
                row=1,
                col=2,
            )

    n_show = min(60, len(rev_add["per_pc_r2_id"]))
    fig.add_trace(
        go.Scatter(
            x=np.arange(1, n_show + 1),
            y=rev_add["per_pc_r2_id"][:n_show],
            mode="lines+markers",
            name="Additive Z → PC",
            marker=dict(size=4),
        ),
        row=2,
        col=1,
    )
    if rev_inter is not None:
        fig.add_trace(
            go.Scatter(
                x=np.arange(1, n_show + 1),
                y=rev_inter["per_pc_r2_id"][:n_show],
                mode="lines+markers",
                name="Shape×Factor Z → PC",
                marker=dict(size=4),
            ),
            row=2,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=np.arange(1, len(rev_add["cum_r2_id"]) + 1),
            y=rev_add["cum_r2_id"],
            mode="lines",
            name="Cum R²_rev (Additive)",
        ),
        row=2,
        col=2,
    )
    if rev_inter is not None:
        fig.add_trace(
            go.Scatter(
                x=np.arange(1, len(rev_inter["cum_r2_id"]) + 1),
                y=rev_inter["cum_r2_id"],
                mode="lines",
                name="Cum R²_rev (Interaction)",
            ),
            row=2,
            col=2,
        )

    fig.update_xaxes(title_text="Principal Component", row=1, col=1)
    fig.update_xaxes(title_text="Top-k PCs", type="log", row=1, col=2)
    fig.update_xaxes(title_text="Principal Component", row=2, col=1)
    fig.update_xaxes(title_text="Top-k PCs", row=2, col=2)
    fig.update_yaxes(range=[0, 1.05], title_text="Variance Ratio", row=1, col=1)
    fig.update_yaxes(range=[-0.1, 1.05], title_text="R² / Accuracy", row=1, col=2)
    fig.update_yaxes(range=[-0.1, 1.05], title_text="R²_rev", row=2, col=1)
    fig.update_yaxes(range=[-0.1, 1.05], title_text="Cumulative R²_rev", row=2, col=2)
    fig.update_layout(
        template="plotly_white",
        title=f"{title_prefix} — Linear Representation Diagnostics (arXiv:2610.22655)",
        height=850,
        width=1350,
        legend=dict(font=dict(size=10)),
    )
    return fig


def make_conditioned_pca_grid(
    centroids_by_shape: dict[int, tuple[np.ndarray, np.ndarray]],
    shape_label_map,
    factor_name: str,
    is_cyclic: bool,
    mode: str,
    global_pca: PCA | None = None,
    global_pc_pair: tuple[int, int] = (0, 1),
    title_prefix: str = "",
) -> go.Figure:
    """Grid of 2D PCA centroid plots conditioned on each shape individually."""
    shape_ids = sorted(centroids_by_shape.keys())
    n_shapes = len(shape_ids)
    cols = min(4, max(1, n_shapes))
    rows = int(np.ceil(n_shapes / cols))

    def _shape_name(s: int) -> str:
        if shape_label_map is not None:
            return str(shape_label_map(np.array([s]))[0])
        return f"Shape {s}"

    subtitles = [_shape_name(s) for s in shape_ids]
    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=subtitles,
        horizontal_spacing=0.06,
        vertical_spacing=0.10,
    )

    colorscale = "HSV" if is_cyclic else "Viridis"
    all_vals = np.concatenate([centroids_by_shape[s][0] for s in shape_ids])
    cmin, cmax = float(all_vals.min()), float(all_vals.max())

    # Compute shared global axis limits when mode == 'global'
    if mode == "global":
        assert global_pca is not None
        pc_a, pc_b = global_pc_pair
        all_coords = []
        for s in shape_ids:
            _, C = centroids_by_shape[s]
            proj = global_pca.transform(C)
            all_coords.append(proj[:, [pc_a, pc_b]])
        stacked = np.concatenate(all_coords, axis=0)
        pad_x = 0.08 * max(1e-6, stacked[:, 0].max() - stacked[:, 0].min())
        pad_y = 0.08 * max(1e-6, stacked[:, 1].max() - stacked[:, 1].min())
        gx_range = [float(stacked[:, 0].min() - pad_x), float(stacked[:, 0].max() + pad_x)]
        gy_range = [float(stacked[:, 1].min() - pad_y), float(stacked[:, 1].max() + pad_y)]
    else:
        pc_a, pc_b = 0, 1
        gx_range = gy_range = None

    for idx, s in enumerate(shape_ids):
        r = idx // cols + 1
        c = idx % cols + 1
        vals, C = centroids_by_shape[s]

        if mode == "local":
            n_comp = min(2, C.shape[0], C.shape[1])
            loc_pca = PCA(n_components=n_comp).fit(C)
            xy = loc_pca.transform(C)
            if xy.shape[1] == 1:
                xy = np.concatenate([xy, np.zeros_like(xy)], axis=1)
            ev_txt = f"EV: {loc_pca.explained_variance_ratio_[:2].sum():.2f}"
            fig.update_xaxes(title_text=f"PC1 ({ev_txt})", row=r, col=c, title_font=dict(size=9))
            fig.update_yaxes(title_text="PC2", row=r, col=c, title_font=dict(size=9))
        else:
            proj = global_pca.transform(C)
            xy = proj[:, [pc_a, pc_b]]
            fig.update_xaxes(
                title_text=f"Global PC{pc_a + 1}", range=gx_range, row=r, col=c, title_font=dict(size=9)
            )
            fig.update_yaxes(
                title_text=f"Global PC{pc_b + 1}", range=gy_range, row=r, col=c, title_font=dict(size=9)
            )

        # Close loop visually for cyclic factors
        line_x = np.append(xy[:, 0], xy[0, 0]) if is_cyclic else xy[:, 0]
        line_y = np.append(xy[:, 1], xy[0, 1]) if is_cyclic else xy[:, 1]
        fig.add_trace(
            go.Scatter(
                x=line_x,
                y=line_y,
                mode="lines",
                line=dict(color="rgba(120,120,120,0.45)", width=1.2),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=r,
            col=c,
        )
        fig.add_trace(
            go.Scatter(
                x=xy[:, 0],
                y=xy[:, 1],
                mode="markers",
                marker=dict(
                    size=8,
                    color=vals,
                    colorscale=colorscale,
                    cmin=cmin,
                    cmax=cmax,
                    showscale=(idx == 0),
                    colorbar=dict(title=factor_name) if idx == 0 else None,
                    line=dict(width=0.5, color="rgba(0,0,0,0.35)"),
                ),
                showlegend=False,
                text=[f"{_shape_name(s)} | {factor_name}={v:.3f}" for v in vals],
                hoverinfo="text",
            ),
            row=r,
            col=c,
        )

    mode_label = (
        "Local PCA (fit per shape)"
        if mode == "local"
        else f"Shared Global PCA (PC{pc_a + 1} vs PC{pc_b + 1})"
    )
    fig.update_layout(
        template="plotly_white",
        title=f"{title_prefix} — {factor_name} conditioned on shape ({mode_label})",
        height=max(320, 260 * rows),
        width=max(420, 320 * cols),
        margin=dict(l=45, r=80, t=70, b=45),
    )
    return fig


def make_marginalized_variance_plot(
    centroids_by_shape: dict[int, tuple[np.ndarray, np.ndarray]],
    global_pca: PCA,
    global_pc_pair: tuple[int, int],
    factor_name: str,
    title_prefix: str = "",
) -> tuple[go.Figure, dict]:
    """Plot factor trajectory marginalized over shapes with +/-1 std shaded band.

    Each shape's centroids are mean-centered first to remove the constant shape offset
    (random intercept), isolating how much the *factor effect itself* varies across shapes
    (random slope / interaction).
    """
    shape_ids = sorted(centroids_by_shape.keys())
    # Find common factor values across all shapes
    common_vals = set(centroids_by_shape[shape_ids[0]][0].tolist())
    for s in shape_ids[1:]:
        common_vals &= set(centroids_by_shape[s][0].tolist())
    common_vals_arr = np.array(sorted(common_vals), dtype=np.float64)

    aligned = []
    for s in shape_ids:
        vals, C = centroids_by_shape[s]
        val_to_idx = {float(v): i for i, v in enumerate(vals)}
        idx = [val_to_idx[float(v)] for v in common_vals_arr]
        Cs = C[idx]
        Cs = Cs - Cs.mean(axis=0, keepdims=True)
        aligned.append(Cs)
    # Shape: (n_shapes, n_vals, D)
    stack = np.stack(aligned, axis=0)

    # Full-space variance decomposition (across shapes vs. shared mean trajectory)
    mean_traj = stack.mean(axis=0)  # (n_vals, D)
    signal_var = float(np.mean(np.sum(mean_traj**2, axis=1)))
    cross_shape_var = float(np.mean(np.sum((stack - mean_traj[None]) ** 2, axis=2)))
    total_var = signal_var + cross_shape_var
    stats = {
        "factor": factor_name,
        "signal_var": signal_var,
        "cross_shape_var": cross_shape_var,
        "cross_shape_var_ratio": cross_shape_var / total_var if total_var > 0 else 0.0,
    }

    # Project centered centroids into the top-2 factor-aligned global PCs (no PCA mean shift)
    proj_stack = np.einsum("svd,kd->svk", stack, global_pca.components_[list(global_pc_pair)])
    mean_proj = proj_stack.mean(axis=0)  # (n_vals, 2)
    std_proj = proj_stack.std(axis=0)  # (n_vals, 2)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Global PC{global_pc_pair[0] + 1} (mean ± 1 std across shapes)",
            f"Global PC{global_pc_pair[1] + 1} (mean ± 1 std across shapes)",
        ),
    )

    colors = [("rgba(31,119,180,1.0)", "rgba(31,119,180,0.22)"), ("rgba(255,127,14,1.0)", "rgba(255,127,14,0.22)")]
    x_rev = common_vals_arr[::-1]
    for col_idx in range(2):
        line_c, fill_c = colors[col_idx]
        mu = mean_proj[:, col_idx]
        sd = std_proj[:, col_idx]
        upper = mu + sd
        lower = mu - sd
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([common_vals_arr, x_rev]),
                y=np.concatenate([upper, lower[::-1]]),
                fill="toself",
                fillcolor=fill_c,
                line=dict(color="rgba(0,0,0,0)"),
                name=f"±1 std (PC{global_pc_pair[col_idx] + 1})",
                hoverinfo="skip",
            ),
            row=1,
            col=col_idx + 1,
        )
        fig.add_trace(
            go.Scatter(
                x=common_vals_arr,
                y=mu,
                mode="lines+markers",
                line=dict(color=line_c, width=2),
                marker=dict(size=6),
                name=f"Mean (PC{global_pc_pair[col_idx] + 1})",
            ),
            row=1,
            col=col_idx + 1,
        )
        fig.update_xaxes(title_text=factor_name, row=1, col=col_idx + 1)
        fig.update_yaxes(title_text=f"Centered Global PC{global_pc_pair[col_idx] + 1}", row=1, col=col_idx + 1)

    fig.update_layout(
        template="plotly_white",
        title=(
            f"{title_prefix} — {factor_name} marginalized over shapes "
            f"(cross-shape var ratio={stats['cross_shape_var_ratio']:.3f})"
        ),
        height=420,
        width=1150,
        showlegend=False,
        margin=dict(l=55, r=30, t=70, b=50),
    )
    return fig, stats


def make_cross_shape_variance_summary(
    var_stats: list[dict], title_prefix: str = ""
) -> go.Figure:
    factors = [r["factor"] for r in var_stats]
    ratios = [r["cross_shape_var_ratio"] for r in var_stats]

    fig = go.Figure(
        data=[
            go.Bar(
                x=factors,
                y=ratios,
                text=[f"{v:.3f}" for v in ratios],
                textposition="auto",
                marker_color="#4C78A8",
            )
        ]
    )
    fig.update_layout(
        template="plotly_white",
        title=(
            f"{title_prefix} — Cross-shape variance ratio by factor "
            "(0 = shape-invariant, 1 = fully shape-dependent)"
        ),
        xaxis_title="Factor",
        yaxis_title="Cross-shape Var / Total Factor Var",
        yaxis=dict(range=[0.0, 1.05]),
        height=420,
        width=max(560, 110 * len(factors) + 140),
    )
    return fig


def make_alignment_heatmap(
    shape_ids: list[int],
    mat: np.ndarray,
    shape_label_map,
    factor_name: str,
    rank: int,
    title_prefix: str,
) -> go.Figure:
    labels = [
        str(shape_label_map(np.array([s]))[0]) if shape_label_map is not None else f"Shape {s}"
        for s in shape_ids
    ]
    off_diag = mat[~np.eye(len(shape_ids), dtype=bool)]
    mean_off = float(off_diag.mean()) if len(off_diag) > 0 else 1.0

    fig = go.Figure(
        data=go.Heatmap(
            z=mat,
            x=labels,
            y=labels,
            zmin=0.0,
            zmax=1.0,
            colorscale="Viridis",
            text=np.round(mat, 2),
            texttemplate="%{text}",
            colorbar=dict(title="Overlap"),
        )
    )
    fig.update_layout(
        template="plotly_white",
        title=(
            f"{title_prefix} — Cross-shape subspace alignment for '{factor_name}' "
            f"(rank={rank}, mean off-diag={mean_off:.3f})"
        ),
        xaxis_title="Shape",
        yaxis_title="Shape",
        width=max(560, 56 * len(labels) + 180),
        height=max(500, 50 * len(labels) + 160),
    )
    return fig


def compute_cyclic_fourier_analysis(
    embeddings: np.ndarray,
    factor_values: np.ndarray,
    factor_idx: int,
    factor_name: str,
    pca: PCA,
    shape_idx: int | None = None,
    shape_label_map=None,
) -> tuple[go.Figure | None, list[dict]]:
    """Compute Fourier harmonic power spectrum along a cyclic factor.

    Produces:
    - Global fraction of marginalized centroid variance at each harmonic m = 1..N//2
    - Per-PC harmonic fraction heatmap for the top 20 global PCs
    - Per-shape harmonic fraction heatmap (when shape_idx is available)
    """
    fvals = factor_values[:, factor_idx]
    u_vals = np.sort(np.unique(fvals))
    n_angles = len(u_vals)
    if n_angles < 4:
        return None, []

    # Global centroids marginalized over all other factors
    C_global = np.stack([embeddings[fvals == v].mean(axis=0) for v in u_vals], axis=0)
    Cc = C_global - C_global.mean(axis=0, keepdims=True)
    n_pcs = min(20, pca.components_.shape[0])
    P_global = Cc @ pca.components_.T  # (n_angles, D)

    # rfft along angle axis; double non-DC, non-Nyquist power so frequencies sum to 1.0
    def _harmonic_power(arr: np.ndarray) -> np.ndarray:
        F = np.fft.rfft(arr, axis=0)
        mag2 = np.abs(F) ** 2
        if n_angles % 2 == 0:
            mag2[1:-1] *= 2.0
        else:
            mag2[1:] *= 2.0
        return mag2[1:]  # drop DC (m=0), shape: (n_freq, ...)

    freqs = np.arange(1, n_angles // 2 + 1)
    pow_all_dims = _harmonic_power(P_global).sum(axis=1)  # (n_freq,)
    total_pow = float(pow_all_dims.sum())
    frac_global = pow_all_dims / total_pow if total_pow > 0 else np.zeros_like(pow_all_dims)

    # Per-PC harmonic power (normalized within each PC's centroid variance)
    pow_pc = _harmonic_power(P_global[:, :n_pcs])  # (n_freq, n_pcs)
    pc_totals = pow_pc.sum(axis=0, keepdims=True)
    frac_pc = np.where(pc_totals > 1e-12, pow_pc / np.maximum(pc_totals, 1e-12), 0.0)

    # Per-shape harmonic spectrum
    shape_labels: list[str] = []
    frac_shapes: np.ndarray | None = None
    if shape_idx is not None:
        shapes = factor_values[:, shape_idx].astype(int)
        u_shapes = np.sort(np.unique(shapes))
        rows_s = []
        for s in u_shapes:
            s_mask = shapes == s
            cs = []
            for v in u_vals:
                m = s_mask & (fvals == v)
                if not np.any(m):
                    break
                cs.append(embeddings[m].mean(axis=0))
            if len(cs) != n_angles:
                continue
            Cs = np.stack(cs, axis=0)
            Cs = Cs - Cs.mean(axis=0, keepdims=True)
            ps = _harmonic_power(Cs).sum(axis=1)
            st = float(ps.sum())
            rows_s.append(ps / st if st > 0 else np.zeros_like(ps))
            lbl = (
                str(shape_label_map(np.array([s]))[0])
                if shape_label_map is not None
                else f"Shape {s}"
            )
            shape_labels.append(lbl)
        if rows_s:
            frac_shapes = np.stack(rows_s, axis=0)  # (n_shapes, n_freq)

    # Build figure
    has_shapes = frac_shapes is not None
    fig = make_subplots(
        rows=1,
        cols=3 if has_shapes else 2,
        subplot_titles=(
            (
                "Global Centroid Power by Harmonic m",
                f"Per-PC Harmonic Share (Top {n_pcs} PCs)",
                "Per-Shape Harmonic Share",
            )
            if has_shapes
            else (
                "Global Centroid Power by Harmonic m",
                f"Per-PC Harmonic Share (Top {n_pcs} PCs)",
            )
        ),
        horizontal_spacing=0.07,
    )

    fig.add_trace(
        go.Bar(
            x=[f"m={m}" for m in freqs],
            y=frac_global,
            text=[f"{v:.2f}" for v in frac_global],
            textposition="auto",
            marker_color="#4C78A8",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.update_yaxes(title_text="Fraction of Centroid Variance", range=[0, 1.05], row=1, col=1)
    fig.update_xaxes(title_text="Harmonic Frequency m", row=1, col=1)

    fig.add_trace(
        go.Heatmap(
            z=frac_pc.T,
            x=[f"m={m}" for m in freqs],
            y=[f"PC{j + 1}" for j in range(n_pcs)],
            zmin=0.0,
            zmax=1.0,
            colorscale="Viridis",
            showscale=(not has_shapes),
            colorbar=dict(title="Share") if not has_shapes else None,
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Harmonic Frequency m", row=1, col=2)

    if has_shapes and frac_shapes is not None:
        fig.add_trace(
            go.Heatmap(
                z=frac_shapes,
                x=[f"m={m}" for m in freqs],
                y=shape_labels,
                zmin=0.0,
                zmax=1.0,
                colorscale="Viridis",
                text=np.round(frac_shapes, 2),
                texttemplate="%{text}",
                colorbar=dict(title="Share"),
            ),
            row=1,
            col=3,
        )
        fig.update_xaxes(title_text="Harmonic Frequency m", row=1, col=3)

    fig.update_layout(
        template="plotly_white",
        title=(
            f"Fourier Harmonic Spectrum — '{factor_name}' "
            f"({n_angles} angles; m=1: 360°, m=2: 180°, m=4: 90°)"
        ),
        height=520,
        width=1550 if has_shapes else 1050,
        margin=dict(l=55, r=60, t=70, b=55),
    )

    spec_rows = [
        {"harmonic_m": int(m), "period_deg": 360.0 / float(m), "global_power_frac": float(frac_global[i])}
        for i, m in enumerate(freqs)
    ]
    return fig, spec_rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_analysis(
    train_embeddings: np.ndarray,
    train_factors: np.ndarray,
    factor_names: list[str],
    run_dir: Path,
    title_prefix: str,
    test_embeddings: np.ndarray | None = None,
    test_factors: np.ndarray | None = None,
    shape_factor_name: str | None = None,
    shape_label_map=None,
    ridge_alpha: float = 1.0,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> dict:
    """Run all diagnostics and generate figures. Pure NumPy/sklearn/Plotly core."""
    run_dir.mkdir(parents=True, exist_ok=True)

    # Resolve conditioning shape factor
    if shape_factor_name is None:
        for candidate in ("object", "shape"):
            if candidate in factor_names:
                shape_factor_name = candidate
                break
    shape_idx = (
        factor_names.index(shape_factor_name)
        if shape_factor_name is not None and shape_factor_name in factor_names
        else None
    )

    # Split train into fit/id_val so all ID R^2 metrics are out-of-sample
    indices = np.arange(len(train_embeddings))
    fit_idx, val_idx = train_test_split(
        indices, test_size=val_fraction, random_state=seed, shuffle=True
    )
    emb_fit, fac_fit = train_embeddings[fit_idx], train_factors[fit_idx]
    emb_val, fac_val = train_embeddings[val_idx], train_factors[val_idx]

    # Fit PCA strictly on emb_fit (never leaking val or OOD test)
    _logger.info("Fitting PCA on training split...")
    pca = PCA().fit(emb_fit)
    P_fit = pca.transform(emb_fit)
    P_val = pca.transform(emb_val)
    P_ood = pca.transform(test_embeddings) if test_embeddings is not None else None
    evr = pca.explained_variance_ratio_
    entropy_rank, part_ratio = compute_effective_rank(evr)

    _logger.info(
        f"PCA effective rank: entropy={entropy_rank:.2f}, participation_ratio={part_ratio:.2f} "
        f"| PC1-3={evr[:3].sum():.4f}"
    )

    # Build encoded factor matrices (reference categories/stats from fac_fit)
    Z_fit_add, fit_per_factor = build_design_matrix(fac_fit, factor_names, ref_factor_values=fac_fit)
    Z_val_add, val_per_factor = build_design_matrix(fac_val, factor_names, ref_factor_values=fac_fit)
    Z_ood_add, ood_per_factor = (
        build_design_matrix(test_factors, factor_names, ref_factor_values=fac_fit)
        if test_factors is not None
        else (None, None)
    )

    # Forward predictivity vs top-k PCs (D2)
    k_values = _choose_k_values(P_fit.shape[1])
    _logger.info(f"Running forward probe vs top-k PCs (k={k_values})...")
    forward_rows = compute_forward_vs_k(
        train_proj=P_fit,
        val_proj=P_val,
        train_per_factor=fit_per_factor,
        val_per_factor=val_per_factor,
        k_values=k_values,
        alpha=ridge_alpha,
        ood_proj=P_ood,
        ood_per_factor=ood_per_factor,
    )
    fwd_fields = ["k", "factor", "kind", "metric", "id_val_score"]
    if P_ood is not None:
        fwd_fields.append("ood_test_score")
    _write_csv(run_dir / "forward_vs_k.csv", fwd_fields, forward_rows)

    # Reverse predictivity (D1): additive vs shape-interaction
    _logger.info("Computing reverse predictivity (additive Z -> PC)...")
    rev_add = compute_reverse_predictivity(
        Z_train=Z_fit_add,
        P_train=P_fit,
        Z_val=Z_val_add,
        P_val=P_val,
        explained_var=evr,
        alpha=ridge_alpha,
        Z_ood=Z_ood_add,
        P_ood=P_ood,
    )

    rev_inter = None
    if shape_factor_name is not None and shape_factor_name in fit_per_factor:
        _logger.info(
            f"Computing reverse predictivity ({shape_factor_name} x factor interaction Z -> PC)..."
        )
        Z_fit_int, _ = build_design_matrix(
            fac_fit,
            factor_names,
            ref_factor_values=fac_fit,
            include_interactions_with=shape_factor_name,
        )
        Z_val_int, _ = build_design_matrix(
            fac_val,
            factor_names,
            ref_factor_values=fac_fit,
            include_interactions_with=shape_factor_name,
        )
        Z_ood_int = (
            build_design_matrix(
                test_factors,
                factor_names,
                ref_factor_values=fac_fit,
                include_interactions_with=shape_factor_name,
            )[0]
            if test_factors is not None
            else None
        )
        rev_inter = compute_reverse_predictivity(
            Z_train=Z_fit_int,
            P_train=P_fit,
            Z_val=Z_val_int,
            P_val=P_val,
            explained_var=evr,
            alpha=ridge_alpha,
            Z_ood=Z_ood_int,
            P_ood=P_ood,
        )

    # Single-factor R^2 per PC (used both for CSV and choosing global factor-aligned PC pair)
    single_r2_per_pc = compute_per_pc_single_factor_r2(
        P_val=P_val,
        val_per_factor=val_per_factor,
        P_train=P_fit,
        train_per_factor=fit_per_factor,
        alpha=ridge_alpha,
    )

    # Nonlinear (one-hot binned) R^2 for discrete cyclic factors on the full val split
    # Captures ALL harmonics/nonlinearities at once (e.g. m=2, m=4 on rotation_y)
    cat_cyclic_r2_per_pc: dict[str, np.ndarray] = {}
    nl_Z_fit_blocks = []
    nl_Z_val_blocks = []
    has_cyclic_binned = False
    for fi, fname in enumerate(factor_names):
        if np.std(fac_fit[:, fi]) < 1e-8:
            continue
        if fname in ALL_CYCLIC_FACTORS and len(np.unique(fac_fit[:, fi])) <= 64:
            has_cyclic_binned = True
            cats = np.sort(np.unique(fac_fit[:, fi])).reshape(-1, 1)
            enc = OneHotEncoder(
                categories=[cats.ravel()], sparse_output=False, handle_unknown="ignore"
            ).fit(cats)
            oh_fit = enc.transform(fac_fit[:, fi].reshape(-1, 1))
            oh_val = enc.transform(fac_val[:, fi].reshape(-1, 1))
            nl_Z_fit_blocks.append(oh_fit)
            nl_Z_val_blocks.append(oh_val)
            # Single-factor nonlinear R^2 per PC
            reg = Ridge(alpha=ridge_alpha).fit(oh_fit, P_fit)
            pred = reg.predict(oh_val)
            var_val = np.var(P_val, axis=0)
            mse_val = np.mean((P_val - pred) ** 2, axis=0)
            cat_cyclic_r2_per_pc[fname] = np.clip(
                np.where(var_val > 1e-12, 1.0 - mse_val / var_val, 0.0), 0.0, 1.0
            )
        else:
            nl_Z_fit_blocks.append(fit_per_factor[fname][0])
            nl_Z_val_blocks.append(val_per_factor[fname][0])

    rev_nl_cyclic = None
    if has_cyclic_binned:
        _logger.info("Computing reverse predictivity with binned (all-harmonic) cyclic factors...")
        rev_nl_cyclic = compute_reverse_predictivity(
            Z_train=np.concatenate(nl_Z_fit_blocks, axis=1),
            P_train=P_fit,
            Z_val=np.concatenate(nl_Z_val_blocks, axis=1),
            P_val=P_val,
            explained_var=evr,
            alpha=ridge_alpha,
        )

    # Write per_pc_metrics.csv
    cum_var = np.cumsum(evr)
    per_pc_rows = []
    for j in range(len(evr)):
        row = {
            "pc": j + 1,
            "explained_var_ratio": float(evr[j]),
            "cumulative_var_ratio": float(cum_var[j]),
            "rev_r2_additive_id": float(rev_add["per_pc_r2_id"][j]),
            "cum_rev_r2_additive_id": float(rev_add["cum_r2_id"][j]),
        }
        if rev_inter is not None:
            row["rev_r2_interaction_id"] = float(rev_inter["per_pc_r2_id"][j])
            row["cum_rev_r2_interaction_id"] = float(rev_inter["cum_r2_id"][j])
        if rev_nl_cyclic is not None:
            row["rev_r2_nonlinear_cyclic_id"] = float(rev_nl_cyclic["per_pc_r2_id"][j])
        if "per_pc_r2_ood" in rev_add:
            row["rev_r2_additive_ood"] = float(rev_add["per_pc_r2_ood"][j])
        for fname, arr in single_r2_per_pc.items():
            row[f"single_r2_{fname}"] = float(arr[j])
        for fname, arr in cat_cyclic_r2_per_pc.items():
            row[f"single_r2_binned_{fname}"] = float(arr[j])
        per_pc_rows.append(row)
    _write_csv(run_dir / "per_pc_metrics.csv", list(per_pc_rows[0].keys()), per_pc_rows)

    # Diagnostics overview figure
    diag_fig = make_diagnostics_overview_figure(
        evr=evr,
        forward_rows=forward_rows,
        rev_add=rev_add,
        rev_inter=rev_inter,
        title_prefix=title_prefix,
    )
    _try_write_image(diag_fig, run_dir / "diagnostics_overview.png", width=1350, height=850)

    # Conditioned per-shape PCA plots & cross-shape subspace alignment
    alignment_summary: dict[str, float] = {}
    cross_shape_var_stats: list[dict] = []
    if shape_idx is not None:
        all_emb = (
            np.concatenate([train_embeddings, test_embeddings], axis=0)
            if test_embeddings is not None
            else train_embeddings
        )
        all_fac = (
            np.concatenate([train_factors, test_factors], axis=0)
            if test_factors is not None
            else train_factors
        )
        for fi, fname in enumerate(factor_names):
            if fi == shape_idx or np.std(all_fac[:, fi]) < 1e-8:
                continue
            centroids = compute_centroids_by_shape_and_factor(
                all_emb, all_fac, shape_idx=shape_idx, factor_idx=fi
            )
            if len(centroids) < 2:
                continue

            is_cyclic = fname in ALL_CYCLIC_FACTORS
            rank = 2 if is_cyclic else 1

            # Choose the top-2 global PCs most aligned with this factor (by variance-weighted R^2)
            if fname in single_r2_per_pc:
                score = single_r2_per_pc[fname] * evr
                top2 = np.argsort(score)[::-1][:2]
                pc_pair = (int(top2[0]), int(top2[1]))
            else:
                pc_pair = (0, 1)

            local_fig = make_conditioned_pca_grid(
                centroids_by_shape=centroids,
                shape_label_map=shape_label_map,
                factor_name=fname,
                is_cyclic=is_cyclic,
                mode="local",
                title_prefix=title_prefix,
            )
            _try_write_image(local_fig, run_dir / f"conditioned_pca_{fname}_local.png")

            global_fig = make_conditioned_pca_grid(
                centroids_by_shape=centroids,
                shape_label_map=shape_label_map,
                factor_name=fname,
                is_cyclic=is_cyclic,
                mode="global",
                global_pca=pca,
                global_pc_pair=pc_pair,
                title_prefix=title_prefix,
            )
            _try_write_image(global_fig, run_dir / f"conditioned_pca_{fname}_global.png")

            marg_fig, v_stats = make_marginalized_variance_plot(
                centroids_by_shape=centroids,
                global_pca=pca,
                global_pc_pair=pc_pair,
                factor_name=fname,
                title_prefix=title_prefix,
            )
            cross_shape_var_stats.append(v_stats)
            _try_write_image(
                marg_fig,
                run_dir / f"marginalized_over_shape_{fname}.png",
                width=1150,
                height=420,
            )

            if is_cyclic:
                f_fig, spec_rows = compute_cyclic_fourier_analysis(
                    embeddings=all_emb,
                    factor_values=all_fac,
                    factor_idx=fi,
                    factor_name=fname,
                    pca=pca,
                    shape_idx=shape_idx,
                    shape_label_map=shape_label_map,
                )
                if f_fig is not None and spec_rows:
                    _write_csv(
                        run_dir / f"fourier_spectrum_{fname}.csv",
                        ["harmonic_m", "period_deg", "global_power_frac"],
                        spec_rows,
                    )
                    _try_write_image(
                        f_fig,
                        run_dir / f"fourier_analysis_{fname}.png",
                        width=1550,
                        height=520,
                    )

            shape_ids, mat = compute_subspace_alignment(centroids, rank=rank)
            off_diag = mat[~np.eye(len(shape_ids), dtype=bool)]
            alignment_summary[fname] = float(off_diag.mean()) if len(off_diag) > 0 else 1.0

            align_fig = make_alignment_heatmap(
                shape_ids=shape_ids,
                mat=mat,
                shape_label_map=shape_label_map,
                factor_name=fname,
                rank=rank,
                title_prefix=title_prefix,
            )
            _try_write_image(align_fig, run_dir / f"subspace_alignment_{fname}.png", width=800, height=700)

            s_labels = [
                str(shape_label_map(np.array([s]))[0]) if shape_label_map is not None else str(s)
                for s in shape_ids
            ]
            align_rows = [
                {"shape": s_labels[i], **{s_labels[j]: float(mat[i, j]) for j in range(len(shape_ids))}}
                for i in range(len(shape_ids))
            ]
            _write_csv(
                run_dir / f"subspace_alignment_{fname}.csv",
                ["shape"] + s_labels,
                align_rows,
            )

        if cross_shape_var_stats:
            _write_csv(
                run_dir / "cross_shape_variance_summary.csv",
                ["factor", "signal_var", "cross_shape_var", "cross_shape_var_ratio"],
                cross_shape_var_stats,
            )
            var_sum_fig = make_cross_shape_variance_summary(
                cross_shape_var_stats, title_prefix=title_prefix
            )
            _try_write_image(
                var_sum_fig,
                run_dir / "cross_shape_variance_summary.png",
                width=800,
                height=420,
            )

    # Summary CSV
    summary_rows = [
        {"metric": "n_train_fit", "value": len(emb_fit)},
        {"metric": "n_train_val", "value": len(emb_val)},
        {"metric": "n_ood_test", "value": len(test_embeddings) if test_embeddings is not None else 0},
        {"metric": "embedding_dim", "value": train_embeddings.shape[1]},
        {"metric": "pca_var_pc1_3", "value": float(evr[:3].sum())},
        {"metric": "pca_var_pc1_10", "value": float(evr[:10].sum())},
        {"metric": "pca_n_components_90pct", "value": int(np.searchsorted(cum_var, 0.90) + 1)},
        {"metric": "pca_n_components_95pct", "value": int(np.searchsorted(cum_var, 0.95) + 1)},
        {"metric": "effective_rank_entropy", "value": entropy_rank},
        {"metric": "participation_ratio", "value": part_ratio},
        {"metric": "rev_r2_additive_id", "value": rev_add["total_r2_id"]},
    ]
    if rev_inter is not None:
        summary_rows.append({"metric": "rev_r2_interaction_id", "value": rev_inter["total_r2_id"]})
        summary_rows.append(
            {
                "metric": "rev_r2_interaction_gain_id",
                "value": rev_inter["total_r2_id"] - rev_add["total_r2_id"],
            }
        )
    if rev_nl_cyclic is not None:
        summary_rows.append(
            {"metric": "rev_r2_nonlinear_cyclic_id", "value": rev_nl_cyclic["total_r2_id"]}
        )
        summary_rows.append(
            {
                "metric": "rev_r2_nonlinear_cyclic_gain_id",
                "value": rev_nl_cyclic["total_r2_id"] - rev_add["total_r2_id"],
            }
        )
    for fname, arr in cat_cyclic_r2_per_pc.items():
        summary_rows.append({"metric": f"pc1_single_r2_binned_{fname}", "value": float(arr[0])})
    if "total_r2_ood" in rev_add:
        summary_rows.append({"metric": "rev_r2_additive_ood", "value": rev_add["total_r2_ood"]})
    if P_ood is not None:
        ood_centered = test_embeddings - pca.mean_
        total_ood_energy = float(np.sum(ood_centered**2))
        for k in [3, 10, 20, 50]:
            if k <= P_ood.shape[1]:
                rec_energy = float(np.sum(P_ood[:, :k] ** 2))
                summary_rows.append(
                    {
                        "metric": f"ood_subspace_var_captured_k{k}",
                        "value": rec_energy / total_ood_energy if total_ood_energy > 0 else 0.0,
                    }
                )
    for fname, val in alignment_summary.items():
        summary_rows.append({"metric": f"mean_cross_shape_alignment_{fname}", "value": val})
    for v_stats in cross_shape_var_stats:
        summary_rows.append(
            {
                "metric": f"cross_shape_var_ratio_{v_stats['factor']}",
                "value": v_stats["cross_shape_var_ratio"],
            }
        )

    _write_csv(run_dir / "linear_rep_summary.csv", ["metric", "value"], summary_rows)

    _logger.info("Summary:")
    for r in summary_rows:
        _logger.info(f"  {r['metric']}: {r['value']:.4f}" if isinstance(r["value"], float) else f"  {r['metric']}: {r['value']}")
    _logger.info(f"Saved outputs to {run_dir}")

    return {
        "summary": {r["metric"]: r["value"] for r in summary_rows},
        "alignment": alignment_summary,
    }


def main(
    dataset_name: str,
    model_id: str = "facebook/dinov2-small",
    dataset_path: str | None = None,
    filter_expr: str | None = None,
    output_dir: Path = Path("plots/linear_rep_analysis"),
    embeddings_path: Path | None = None,
    batch_size: int = 128,
    num_workers: int = 4,
    force_recompute: bool = False,
    max_samples: int | None = None,
    random_init: bool = False,
    shape_factor_name: str | None = None,
    ridge_alpha: float = 1.0,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> None:
    model_slug = model_id.replace("/", "__")
    if random_init:
        model_slug = f"{model_slug}__random_init"
    dataset_tag = (
        f"{dataset_name}_n{max_samples}" if max_samples is not None else dataset_name
    )
    run_dir = output_dir / model_slug / dataset_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    emb_path = embeddings_path if embeddings_path is not None else run_dir / "embeddings.npz"

    _logger.info(f"Loading dataset '{dataset_name}'...")
    train_dataset, test_dataset, train_loader, test_loader = load_dataset(
        dataset_name=dataset_name,
        filter_expr=filter_expr,
        batch_size=batch_size,
        num_workers=num_workers,
        dataset_path=dataset_path,
    )
    factor_names = list(type(train_dataset).factors)
    train_factors = train_dataset.factor_values
    if max_samples is not None and len(train_dataset) > max_samples:
        rng = np.random.default_rng(seed)
        sub_idx = np.sort(
            rng.choice(len(train_dataset), size=max_samples, replace=False)
        )
        train_factors = train_factors[sub_idx]
        train_loader = DataLoader(
            Subset(train_dataset, sub_idx),
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
        )
        _logger.info(
            f"Subsampled train to {len(sub_idx)} / {len(train_dataset)} samples"
        )
    else:
        _logger.info(
            f"Loaded {len(train_dataset)} train samples with factors: {factor_names}"
        )

    device = get_device()
    if random_init:
        _logger.info(f"Loading RANDOM-INIT '{model_id}' on {device}...")
        embedder = RandomInitHFVisionEmbedder(model_id=model_id, device=device, seed=seed)
    else:
        _logger.info(f"Loading HuggingFace model '{model_id}' on {device}...")
        embedder = HFVisionEmbedder(model_id=model_id, device=device)

    train_embeddings = load_or_compute_embeddings(
        embeddings_path=emb_path,
        model=embedder,
        loader=train_loader,
        device=device,
        force_recompute=force_recompute,
        split_name="train",
    )
    test_embeddings = None
    test_factors = None
    if test_dataset is not None and test_loader is not None:
        test_embeddings = load_or_compute_embeddings(
            embeddings_path=emb_path,
            model=embedder,
            loader=test_loader,
            device=device,
            force_recompute=force_recompute,
            split_name="test",
        )
        test_factors = test_dataset.factor_values

    shape_label_map = (
        train_dataset.map_shapes if hasattr(train_dataset, "map_shapes") else None
    )
    title_prefix = f"{model_id}{' (random init)' if random_init else ''} | {dataset_name}"

    run_analysis(
        train_embeddings=train_embeddings,
        train_factors=train_factors,
        factor_names=factor_names,
        run_dir=run_dir,
        title_prefix=title_prefix,
        test_embeddings=test_embeddings,
        test_factors=test_factors,
        shape_factor_name=shape_factor_name,
        shape_label_map=shape_label_map,
        ridge_alpha=ridge_alpha,
        val_fraction=val_fraction,
        seed=seed,
    )


def build_parser() -> ArgumentParser:
    p = ArgumentParser(
        description="Linear representation diagnostics (arXiv:2610.22655) and per-shape PCA plots"
    )
    p.add_argument(
        "--dataset_name",
        type=str,
        required=True,
        choices=list(DATASETS.keys()),
    )
    p.add_argument("--dataset_path", type=str, default=None)
    p.add_argument("--model_id", type=str, default="facebook/dinov2-small")
    p.add_argument("--filter_expr", type=str, default=None)
    p.add_argument(
        "--output_dir", type=Path, default=Path("plots/linear_rep_analysis")
    )
    p.add_argument(
        "--embeddings_path",
        type=Path,
        default=None,
        help="Optional path to an existing embeddings.npz cache to reuse",
    )
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--force_recompute", action="store_true")
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument(
        "--random_init",
        action="store_true",
        help="Initialize the same HF architecture with random weights (kernel control)",
    )
    p.add_argument(
        "--shape_factor_name",
        type=str,
        default=None,
        help="Factor to condition on (defaults to 'object' or 'shape')",
    )
    p.add_argument("--ridge_alpha", type=float, default=1.0)
    p.add_argument("--val_fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    main(**vars(build_parser().parse_args()))
