# -*- coding: utf-8 -*-
from __future__ import annotations
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20210913
np.random.seed(SEED)
ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "workspace" / "data_clean"
RND = ROOT / "results" / "Q1" / "experiments" / "round1"
for sub in ("tables", "figures", "metrics"):
    (RND / sub).mkdir(parents=True, exist_ok=True)
CONS = {"A": 0.60, "B": 0.66, "C": 0.72}
TOP_K, CV_SHRINK_K, OVER_PENALTY, LOW_Q = 50, 8.0, 0.25, 25
t_start = time.time()

S = pd.read_csv(CLEAN / "supply_wide.csv", index_col=0)
O = pd.read_csv(CLEAN / "order_wide.csv", index_col=0)
cat = pd.read_csv(CLEAN / "supplier_category.csv", index_col=0)["category"]
Sv, Ov = S.to_numpy(float), O.to_numpy(float)
n, W = Sv.shape
active = Sv > 0
n_active = active.sum(axis=1)
ck = np.array([CONS[cat[i]] for i in S.index])

prod_contrib_raw = Sv.mean(axis=1) / ck
u_prod = np.log1p(prod_contrib_raw)

fulfil_ratio = np.zeros(n)
for i in range(n):
    m = Ov[i] > 0
    if m.any() and Ov[i][m].sum() > 0:
        fulfil_ratio[i] = Sv[i][m].sum() / Ov[i][m].sum()
u_fulfil = np.where(fulfil_ratio <= 1.0, fulfil_ratio,
                    np.maximum(0.0, 1.0 - OVER_PENALTY * (fulfil_ratio - 1.0)))
u_cont = n_active / W

cv = np.full(n, np.nan)
for i in range(n):
    v = Sv[i][active[i]]
    if v.size >= 2 and v.mean() > 0:
        cv[i] = v.std(ddof=1) / v.mean()
cv_pop = float(np.nanmedian(cv))
w_shrink = n_active / (n_active + CV_SHRINK_K)
cv_shrunk = w_shrink * np.where(np.isnan(cv), cv_pop, cv) + (1 - w_shrink) * cv_pop
u_stab = 1.0 / (1.0 + cv_shrunk)

low_raw = np.array([np.percentile(Sv[i][active[i]], LOW_Q) if active[i].any() else 0.0
                    for i in range(n)])
u_low = np.log1p(low_raw)

RAW = pd.DataFrame({
    "prod_contrib": u_prod, "fulfil": u_fulfil, "continuity": u_cont,
    "stability": u_stab, "low_guarantee": u_low,
}, index=S.index)
COLS = list(RAW.columns)

RAW_UNTRANSFORMED = pd.DataFrame({
    "mean_weekly_supply_m3": Sv.mean(axis=1),
    "prod_contrib_m3_product": prod_contrib_raw,
    "fulfil_ratio": fulfil_ratio,
    "active_weeks": n_active,
    "cv_active": cv,
    "cv_shrunk": cv_shrunk,
    f"p{LOW_Q}_active_m3": low_raw,
    "total_supply_m3": Sv.sum(axis=1),
    "category": cat.values,
}, index=S.index)


def minmax(df):
    rng = (df.max() - df.min()).replace(0, np.nan)
    return ((df - df.min()) / rng).fillna(0.0)


def vector_norm(df):
    d = np.sqrt((df.to_numpy(float) ** 2).sum(axis=0))
    d[d == 0] = np.nan
    return pd.DataFrame(df.to_numpy(float) / d, index=df.index, columns=df.columns).fillna(0.0)


NM = minmax(RAW)


def w_critic(df):
    X = minmax(df)
    sd = X.std(ddof=1)
    conflict = (1.0 - X.corr(method="pearson")).sum(axis=0)
    w = sd * conflict
    return w / w.sum()


def w_entropy(df):
    X = minmax(df).replace(0, np.nan)
    p = (X / X.sum()).fillna(0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = -(p * np.log(p.replace(0, np.nan))).sum() / np.log(len(df))
    d = 1.0 - e
    return d / d.sum()


def w_equal(df):
    return pd.Series(1.0 / df.shape[1], index=df.columns)


WEIGHTS = {"critic": w_critic(RAW), "entropy": w_entropy(RAW), "equal": w_equal(RAW)}


def agg_topsis(df, w):
    V = vector_norm(df).to_numpy() * w[df.columns].to_numpy()
    best, worst = V.max(axis=0), V.min(axis=0)
    d_best = np.sqrt(((V - best) ** 2).sum(axis=1))
    d_worst = np.sqrt(((V - worst) ** 2).sum(axis=1))
    denom = d_best + d_worst
    return pd.Series(np.where(denom > 0, d_worst / denom, 0.0), index=df.index)


def agg_wsum(df, w):
    return pd.Series(minmax(df).to_numpy() @ w[df.columns].to_numpy(), index=df.index)


AGG = {"topsis": agg_topsis, "wsum": agg_wsum}
scores = {f"{an}_{wn}": af(RAW, wv) for wn, wv in WEIGHTS.items() for an, af in AGG.items()}
vol_total = pd.Series(Sv.sum(axis=1), index=S.index)
scores["baseline_volume"] = vol_total
MAIN = "topsis_critic"
G = scores[MAIN]


def topset(s, k=TOP_K):
    return set(rank_stable(s).nsmallest(k).index)


def rank_stable(s):
    df = pd.DataFrame({"s": s, "v": vol_total}).sort_values(
        ["s", "v"], ascending=[False, False], kind="mergesort")
    return pd.Series(np.arange(1, len(df) + 1), index=df.index).reindex(s.index)


RANK = rank_stable(G)
top50 = RANK.nsmallest(TOP_K).index.tolist()
print(f"[1/4] indicators + scores done  ({time.time()-t_start:.2f}s)", file=sys.stderr)

rng = np.random.default_rng(SEED)


def overlap(a, b):
    return len(a & b) / TOP_K


base_top = topset(G)
stability = {}
for pct in (0.05, 0.10, 0.20):
    ovs = []
    for _ in range(200):
        w = WEIGHTS["critic"] * (1.0 + rng.uniform(-pct, pct, size=len(COLS)))
        ovs.append(overlap(base_top, topset(agg_topsis(RAW, w / w.sum()))))
    stability[f"weights_pm{int(pct*100)}pct"] = {
        "trials": 200, "mean_overlap": round(float(np.mean(ovs)), 4),
        "min_overlap": round(float(np.min(ovs)), 4)}

combo_names = list(scores)
cross = pd.DataFrame(index=combo_names, columns=combo_names, dtype=float)
spearman = pd.DataFrame(index=combo_names, columns=combo_names, dtype=float)
for a in combo_names:
    for b in combo_names:
        cross.loc[a, b] = overlap(topset(scores[a]), topset(scores[b]))
        spearman.loc[a, b] = scores[a].corr(scores[b], method="spearman")

loo = {}
for c in COLS:
    w = WEIGHTS["critic"].copy()
    w[c] = 0.0
    loo[c] = round(overlap(base_top, topset(agg_topsis(RAW, w / w.sum()))), 4)

sp_raw = RAW.corr(method="spearman")
red_pairs = [{"pair": f"{COLS[i]}~{COLS[j]}", "spearman": round(float(sp_raw.iloc[i, j]), 4)}
             for i in range(len(COLS)) for j in range(i + 1, len(COLS))]
max_abs_sp = max(abs(r["spearman"]) for r in red_pairs)

Xv = NM.to_numpy()
vif = {}
for j, c in enumerate(COLS):
    A = np.column_stack([np.ones(n), np.delete(Xv, j, axis=1)])
    beta, *_ = np.linalg.lstsq(A, Xv[:, j], rcond=None)
    resid = Xv[:, j] - A @ beta
    sst = ((Xv[:, j] - Xv[:, j].mean()) ** 2).sum()
    r2 = 1.0 - (resid ** 2).sum() / sst if sst > 0 else 0.0
    vif[c] = round(float(1.0 / max(1e-12, 1.0 - r2)), 3)

gv = G.to_numpy()
srt = np.sort(gv)
gini_score = float((2 * np.arange(1, n + 1) - n - 1).dot(srt) / (n * srt.sum()))
degeneracy = {
    "unique_scores": int(pd.Series(gv).round(10).nunique()),
    "coefficient_of_variation": round(float(gv.std(ddof=1) / gv.mean()), 4),
    "score_gini": round(gini_score, 4),
    "ties_at_top50_boundary": int(np.isclose(gv, np.sort(gv)[::-1][TOP_K - 1]).sum()),
    "top50_score_mass_share": round(float(np.sort(gv)[::-1][:TOP_K].sum() / gv.sum()), 4),
}

vol_cov = {k: round(float(100 * vol_total[list(topset(s))].sum() / vol_total.sum()), 2)
           for k, s in scores.items()}
cat_mix = {k: cat.loc[list(topset(s))].value_counts().to_dict() for k, s in scores.items()}
print(f"[2/4] robustness done  ({time.time()-t_start:.2f}s)", file=sys.stderr)

T = RND / "tables"
full = pd.DataFrame({
    "rank": RANK, "score_topsis_critic": G.round(6), "category": cat,
}).join(RAW.round(6).add_prefix("idx_")).join(RAW_UNTRANSFORMED.drop(columns=["category"]).round(4))
full = full.sort_values("rank")
full.index.name = "supplier_id"
full.to_csv(T / "q1_all_402_scores.csv", encoding="utf-8-sig")

top_tbl = full.loc[top50, ["rank", "score_topsis_critic", "category", "total_supply_m3",
                           "mean_weekly_supply_m3", "fulfil_ratio", "active_weeks",
                           "cv_shrunk", f"p{LOW_Q}_active_m3"]].copy()
top_tbl.columns = ["排名", "综合得分", "材料分类", "总供货量_m3", "周均供货量_m3",
                   "履约率", "活跃周数", "收缩后CV", f"低位保障_p{LOW_Q}_m3"]
top_tbl.index.name = "供应商ID"
top_tbl.to_csv(T / "q1_top50.csv", encoding="utf-8-sig")

pd.DataFrame(WEIGHTS).round(6).rename_axis("indicator").to_csv(T / "q1_weights.csv", encoding="utf-8-sig")
cross.round(4).to_csv(T / "q1_scheme_top50_overlap.csv", encoding="utf-8-sig")
spearman.round(4).to_csv(T / "q1_scheme_spearman.csv", encoding="utf-8-sig")
pd.DataFrame(red_pairs).to_csv(T / "q1_indicator_redundancy.csv", index=False, encoding="utf-8-sig")
sp_raw.round(4).to_csv(T / "q1_indicator_corr.csv", encoding="utf-8-sig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

for fam in ("Microsoft YaHei", "SimHei", "DejaVu Sans"):
    try:
        matplotlib.font_manager.findfont(fam, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [fam]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"
F = RND / "figures"

INDICATOR_ZH = {"prod_contrib": "产能贡献", "fulfil": "履约率", "continuity": "供货连续性",
                "stability": "稳定性", "low_guarantee": "低位保障"}

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
gs = np.sort(gv)[::-1]
ax[0].plot(np.arange(1, n + 1), gs, lw=1.6, color="#2b6cb0")
ax[0].axvline(TOP_K, ls="--", c="#c53030", lw=1.2)
ax[0].annotate(f"第{TOP_K}名截断\n得分={gs[TOP_K-1]:.4f}", xy=(TOP_K, gs[TOP_K - 1]),
               xytext=(TOP_K + 55, gs[TOP_K - 1] + 0.06),
               arrowprops=dict(arrowstyle="->", color="#c53030", lw=1))
ax[0].set_xlabel("排名"); ax[0].set_ylabel("综合得分（TOPSIS+CRITIC）")
ax[0].set_title("供应商重要性得分分布")
ax[0].grid(alpha=.3)

w = WEIGHTS["critic"].sort_values()
ax[1].barh(range(len(w)), w.to_numpy(), color="#2b6cb0")
ax[1].set_yticks(range(len(w)))
ax[1].set_yticklabels([INDICATOR_ZH.get(c, c) for c in w.index])
for k, v in enumerate(w.to_numpy()):
    ax[1].text(v + .004, k, f"{v:.3f}", va="center", fontsize=9)
ax[1].set_xlabel("CRITIC 权重"); ax[1].set_title("指标权重")
ax[1].set_xlim(0, float(w.max()) * 1.22); ax[1].grid(alpha=.3, axis="x")
fig.tight_layout(); fig.savefig(F / "q1_score_and_weights.pdf", dpi=200); plt.close(fig)

cv_plot = RAW_UNTRANSFORMED["cv_shrunk"].to_numpy()
fig, ax = plt.subplots(figsize=(6.0, 4.2))
sc = ax.scatter(RAW_UNTRANSFORMED["total_supply_m3"] + 1, cv_plot, c=gv, s=18,
                cmap="viridis", alpha=.75)
sel = RAW_UNTRANSFORMED.loc[top50]
ax.scatter(sel["total_supply_m3"] + 1, sel["cv_shrunk"], facecolors="none",
           edgecolors="#c53030", s=64, lw=1.3, label=f"入选前{TOP_K}名")
ax.set_xscale("log"); ax.set_xlabel("总供货量（m³，对数）")
ax.set_ylabel("收缩后变异系数"); ax.set_title("规模—稳定性平面上的入选情形")
ax.legend(fontsize=9); ax.grid(alpha=.3)
fig.colorbar(sc, ax=ax, fraction=.046, label="综合得分")
fig.tight_layout(); fig.savefig(F / "q1_top50_scatter.pdf", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.0, 4.0))
pert_labels = ["±5%", "±10%", "±20%"]
pert_means = [stability[k]["mean_overlap"] for k in ("weights_pm5pct", "weights_pm10pct", "weights_pm20pct")]
pert_mins = [stability[k]["min_overlap"] for k in ("weights_pm5pct", "weights_pm10pct", "weights_pm20pct")]
ax.plot(range(3), pert_means, marker="o", ms=7, lw=2, color="#2b6cb0", label="平均重叠率")
ax.plot(range(3), pert_mins, marker="s", ms=6, lw=1.5, ls="--", color="#c53030", label="最差重叠率")
for i, (mu, mn) in enumerate(zip(pert_means, pert_mins)):
    ax.annotate(f"{mu:.3f}", (i, mu), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
    ax.annotate(f"{mn:.3f}", (i, mn), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=9)
ax.set_xticks(range(3)); ax.set_xticklabels(pert_labels)
ax.set_xlabel("CRITIC 权重扰动幅度")
ax.set_ylabel("Top-50 重叠率")
ax.set_title("权重扰动下 Top-50 名单稳定性（200 次随机扰动）")
ax.set_ylim(0.94, 1.005)
ax.legend(fontsize=9); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(F / "q1_weight_perturbation.pdf", dpi=200); plt.close(fig)
print("[3/4] tables + figures done  (含 3 张 PDF 论文图)", file=sys.stderr)

elapsed = round(time.time() - t_start, 3)
M = RND / "metrics"

metrics = {
    "weights": {k: {c: round(float(v[c]), 6) for c in COLS} for k, v in WEIGHTS.items()},
    "indicator_redundancy": {"pairs": red_pairs, "max_abs_spearman": max_abs_sp, "vif": vif},
    "degeneracy": degeneracy,
    "stability_under_weight_perturbation": stability,
    "leave_one_indicator_out_top50_overlap": loo,
    "top50_overlap_matrix": {a: {b: round(float(cross.loc[a, b]), 4) for b in combo_names}
                             for a in combo_names},
    "spearman_matrix": {a: {b: round(float(spearman.loc[a, b]), 4) for b in combo_names}
                        for a in combo_names},
    "volume_coverage_pct": vol_cov,
    "category_mix": cat_mix,
    "increment_over_baseline": {
        "top50_overlap_with_volume_baseline": round(overlap(base_top, topset(vol_total)), 4),
        "suppliers_differing_from_baseline": TOP_K - len(base_top & topset(vol_total)),
        "volume_coverage_main_pct": vol_cov[MAIN],
        "volume_coverage_baseline_pct": vol_cov["baseline_volume"],
    },
}
with open(M / "q1_metrics.json", "w", encoding="utf-8") as fh:
    json.dump(metrics, fh, ensure_ascii=False, indent=2)

promoted = sorted(base_top - topset(vol_total), key=lambda i: RANK[i])
dropped = sorted(topset(vol_total) - base_top, key=lambda i: -vol_total[i])

run_summary = {
    "schema_version": 1,
    "question_id": "Q1",
    "round": 1,
    "status": "SUCCESS",
    "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "approved_methods": [
        {"id": "M_main", "role": "main_candidate",
         "name": "5指标 + CRITIC赋权 + 加权TOPSIS",
         "decision_ref": "methods/Q1/q1_decisions.jsonl:q1_method_choice"},
        {"id": "M_base", "role": "usable_baseline", "name": "按总供货量降序取前50"},
    ],
    "comparison_variants": ["topsis_entropy", "topsis_equal", "wsum_critic",
                            "wsum_entropy", "wsum_equal"],
    "inputs": [
        "workspace/data_clean/supply_wide.csv",
        "workspace/data_clean/order_wide.csv",
        "workspace/data_clean/supplier_category.csv",
    ],
    "parameters": {"seed": SEED, "top_k": TOP_K, "cv_shrink_k": CV_SHRINK_K,
                   "over_penalty": OVER_PENALTY, "low_quantile": LOW_Q,
                   "consume_rates": CONS},
    "outputs": {
        "tables": [f"results/Q1/experiments/round1/tables/{p.name}" for p in sorted(T.glob('*.csv'))],
        "figures": [f"results/Q1/experiments/round1/figures/{p.name}" for p in sorted(F.glob('*.pdf'))],
        "metrics": ["results/Q1/experiments/round1/metrics/q1_metrics.json"],
    },
    "metric_summary": {
        "suppliers_scored": int(n),
        "weeks_used": int(W),
        "main_scheme": MAIN,
        "critic_weights": {c: round(float(WEIGHTS['critic'][c]), 4) for c in COLS},
        "score_cv": degeneracy["coefficient_of_variation"],
        "unique_scores": degeneracy["unique_scores"],
        "ties_at_cut": degeneracy["ties_at_top50_boundary"],
        "top50_overlap_with_baseline": metrics["increment_over_baseline"]["top50_overlap_with_volume_baseline"],
        "volume_coverage_pct": vol_cov[MAIN],
        "volume_coverage_baseline_pct": vol_cov["baseline_volume"],
        "stability_weights_pm5pct_mean_overlap": stability["weights_pm5pct"]["mean_overlap"],
        "stability_weights_pm20pct_mean_overlap": stability["weights_pm20pct"]["mean_overlap"],
        "max_abs_indicator_spearman": max_abs_sp,
        "max_vif": max(vif.values()),
        "promoted_vs_baseline": promoted,
        "dropped_vs_baseline": dropped,
    },
    "seed": SEED,
    "environment": {"python": platform.python_version(), "numpy": np.__version__,
                    "pandas": pd.__version__, "platform": platform.platform()},
    "runtime_seconds": elapsed,
    "warnings": [],
    "fallback_triggered": False,
}
if degeneracy["ties_at_top50_boundary"] > 1:
    run_summary["warnings"].append(
        f"{degeneracy['ties_at_top50_boundary']} suppliers tie at the top-50 cut; stable tiebreak by total volume then ID applied")
if vol_cov[MAIN] < 90.0:
    run_summary["warnings"].append(
        f"main scheme top-50 covers only {vol_cov[MAIN]}% of historical volume vs baseline {vol_cov['baseline_volume']}%")

with open(RND / "run_summary.json", "w", encoding="utf-8") as fh:
    json.dump(run_summary, fh, ensure_ascii=False, indent=2)

print(f"[4/4] wrote run_summary.json  ({elapsed}s)", file=sys.stderr)
print("\n=== CRITIC weights ===")
for c in COLS:
    print(f"  {c:15s} critic={WEIGHTS['critic'][c]:.4f}  entropy={WEIGHTS['entropy'][c]:.4f}  equal={WEIGHTS['equal'][c]:.4f}")
print(f"\n=== degeneracy ===\n  {degeneracy}")
print(f"\n=== redundancy: max|spearman|={max_abs_sp}  max VIF={max(vif.values())}")
for r in red_pairs:
    print(f"    {r['pair']:32s} {r['spearman']:7.4f}")
print(f"\n=== stability ===")
for k, v in stability.items():
    print(f"  {k}: mean={v['mean_overlap']}  min={v['min_overlap']}")
print(f"\n=== increment over baseline ===")
print(f"  top50 overlap with volume ranking : {metrics['increment_over_baseline']['top50_overlap_with_volume_baseline']}")
print(f"  differing suppliers               : {metrics['increment_over_baseline']['suppliers_differing_from_baseline']}")
print(f"  volume coverage main / baseline   : {vol_cov[MAIN]}% / {vol_cov['baseline_volume']}%")
print(f"  category mix (main)               : {cat_mix[MAIN]}")
print(f"\n  promoted vs baseline: {promoted}")
print(f"  dropped  vs baseline: {dropped}")
print(f"\n=== top-10 ===")
print(top_tbl.head(10).to_string())
if run_summary["warnings"]:
    print("\nWARNINGS:")
    for w_ in run_summary["warnings"]:
        print("  -", w_)
