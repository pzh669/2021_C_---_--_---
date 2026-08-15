# -*- coding: utf-8 -*-
from __future__ import annotations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "workspace" / "data_clean"
ROUND = ROOT / "results" / "Q2" / "experiments" / "round1"
TABLES = ROUND / "tables"
OUT = ROUND / "figures"
P0 = 28_200.0
CONSUMPTION = {"A": 0.60, "B": 0.66, "C": 0.72}
BLUE = "#1f64b5"
RED = "#be1f1b"
GREEN = "#23804a"
INK = "#111111"
GRAY = "#566177"
GRID = "#e5e7eb"


def configure_style():
    for fam in ("Microsoft YaHei", "SimHei", "DejaVu Sans"):
        try:
            matplotlib.font_manager.findfont(fam, fallback_to_default=False)
            plt.rcParams["font.sans-serif"] = [fam]
            break
        except Exception:
            continue
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 12,
        "axes.linewidth": 1.0,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def fmt_int(value):
    return f"{value:,.0f}".replace(",", " ")


def fmt_1(value):
    return f"{value:,.1f}".replace(",", " ")


def save_fig(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", facecolor="white")
    plt.close(fig)


def load_inputs():
    supply = pd.read_csv(CLEAN / "supply_wide.csv", index_col=0)
    order_history = pd.read_csv(CLEAN / "order_wide.csv", index_col=0)
    category = pd.read_csv(CLEAN / "supplier_category.csv", index_col=0)["category"]
    loss_history = pd.read_csv(CLEAN / "loss_rate_wide.csv", index_col=0)
    attachment_a = pd.read_csv(TABLES / "q2_attachment_A.csv", index_col=0)
    attachment_b = pd.read_csv(TABLES / "q2_attachment_B.csv", index_col=0)
    ordering_figure = pd.read_csv(TABLES / "q2_figure1_compensatory_ordering.csv")
    transporter_figure = pd.read_csv(TABLES / "q2_figure2_transporter_allocation.csv")
    phi_figure = pd.read_csv(TABLES / "q2_figure3_phi_sensitivity.csv")
    with open(TABLES / "q2_plot_data.json", encoding="utf-8") as handle:
        plot_data = json.load(handle)

    supply = supply.apply(pd.to_numeric, errors="raise")
    order_history = order_history.apply(pd.to_numeric, errors="raise")
    attachment_a = attachment_a.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    attachment_b = attachment_b.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    numeric_loss = loss_history.apply(pd.to_numeric, errors="coerce")
    loss_rates = numeric_loss.where(numeric_loss > 0).mean(axis=1)
    return {
        "supply": supply,
        "order_history": order_history,
        "category": category,
        "loss_rates": loss_rates,
        "attachment_a": attachment_a,
        "attachment_b": attachment_b,
        "plot_data": plot_data,
        "ordering_figure": ordering_figure,
        "transporter_figure": transporter_figure,
        "phi_figure": phi_figure,
    }


def derive_plan(data):
    supply = data["supply"]
    order_history = data["order_history"]
    category = data["category"]
    loss_rates = data["loss_rates"]
    attachment_a = data["attachment_a"]
    attachment_b = data["attachment_b"]

    weekly_order = attachment_a.iloc[:, 0]
    weekly_order = weekly_order[weekly_order > 0]
    supply_values = supply.to_numpy(float)
    order_values = order_history.to_numpy(float)
    row_index = {supplier: i for i, supplier in enumerate(supply.index)}
    fulfilment = {}
    for supplier in weekly_order.index:
        row = row_index[supplier]
        active_order = order_values[row] > 0
        denominator = order_values[row, active_order].sum()
        fulfilment[supplier] = supply_values[row, active_order].sum() / denominator

    expected_supply = pd.Series(
        {supplier: weekly_order[supplier] * fulfilment[supplier]
         for supplier in weekly_order.index})
    order_pe = sum(weekly_order[supplier] / CONSUMPTION[category[supplier]]
                   for supplier in weekly_order.index)
    supply_pe = sum(expected_supply[supplier] / CONSUMPTION[category[supplier]]
                    for supplier in weekly_order.index)
    planning_loss_rate = float(loss_rates.mean())
    planning_received_pe = sum(
        expected_supply[supplier] * (1 - planning_loss_rate / 100) / CONSUMPTION[category[supplier]]
        for supplier in weekly_order.index)

    transporters = [str(value) for value in loss_rates.index]
    assignments_by_week = []
    weekly_load_rows = []
    for week in range(24):
        week_columns = attachment_b.columns[week * 8: (week + 1) * 8]
        assignment = {}
        loads = {transporter: 0.0 for transporter in transporters}
        for supplier in weekly_order.index:
            values = attachment_b.loc[supplier, week_columns]
            positive = values[values > 0]
            transporter = next(item for item in transporters
                               if str(positive.index[0]).endswith(item))
            assignment[supplier] = transporter
            loads[transporter] += float(positive.iloc[0])
        assignments_by_week.append(assignment)
        weekly_load_rows.append(loads)
    weekly_loads = pd.DataFrame(weekly_load_rows)
    assignment = assignments_by_week[0]
    actual_received_pe = sum(
        expected_supply[supplier] * (1 - float(loss_rates[assignment[supplier]]) / 100)
        / CONSUMPTION[category[supplier]]
        for supplier in weekly_order.index)
    total_supply = float(expected_supply.sum())
    actual_loss_rate = sum(
        expected_supply[supplier] * float(loss_rates[assignment[supplier]])
        for supplier in weekly_order.index) / total_supply

    transport = pd.DataFrame({
        "transporter": transporters,
        "weekly_load_m3": weekly_loads.mean(axis=0).reindex(transporters).to_numpy(float),
        "loss_rate_pct": loss_rates.reindex(transporters).to_numpy(float),
    }).sort_values(["loss_rate_pct", "transporter"], ignore_index=True)
    transport["active"] = transport["weekly_load_m3"] > 1e-6

    return {
        "order_pe": order_pe,
        "supply_pe": supply_pe,
        "planning_received_pe": planning_received_pe,
        "actual_received_pe": actual_received_pe,
        "planning_loss_rate": planning_loss_rate,
        "actual_loss_rate": actual_loss_rate,
        "transport": transport,
    }


def fig_compensatory_ordering(plan, data):
    ordering = data["ordering_figure"]
    order_pe, supply_pe, planning_received = ordering["product_equivalent_m3"].to_numpy(float)
    actual_received = float(plan["actual_received_pe"])

    fig, (ax_chain, ax_compare) = plt.subplots(1, 2, figsize=(18, 20 / 3))
    fig.subplots_adjust(left=0.095, right=0.955, bottom=0.18, top=0.88, wspace=0.40)

    stages = ordering["stage"].tolist()
    values = np.array([order_pe, supply_pe, planning_received])
    y = np.array([2, 1, 0])
    ax_chain.plot(values, y, lw=1.4, color=BLUE, zorder=1)
    ax_chain.scatter(values[:2], y[:2], s=150, color=BLUE, edgecolor="white",
                     linewidth=1.2, zorder=3)
    ax_chain.scatter(planning_received, 0, s=145, facecolor="white", edgecolor=BLUE,
                     linewidth=1.3, zorder=4)
    ax_chain.axvline(P0, ls=(0, (5, 4)), c=BLUE, lw=1.15)
    for value, yi in zip(values, y):
        ax_chain.text(value + 155, yi + (0.18 if yi else 0.02), fmt_1(value), ha="left",
                      va="center" if yi == 0 else "bottom", fontsize=17, color=INK)
    ax_chain.annotate(f"履约扣减  {fmt_1(order_pe - supply_pe)}", xy=(30_720, 1.50),
                      xytext=(30_720, 1.75),
                      arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.1),
                      color=RED, ha="center", va="bottom", fontsize=17)
    ax_chain.annotate(f"规划损耗  {fmt_1(supply_pe - planning_received)}",
                      xy=(28_270, 0.35), xytext=(28_620, 0.35),
                      arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.1),
                      color=RED, ha="left", va="center", fontsize=17)
    ax_chain.text(P0 + 195, -0.36, "满产线 28 200", color=BLUE, ha="left",
                  va="center", fontsize=17)
    ax_chain.set_yticks(y, stages)
    ax_chain.set_ylim(-0.50, 2.50)
    ax_chain.set_xlim(27_600, 33_000)
    ax_chain.xaxis.set_major_locator(MultipleLocator(1_000))
    ax_chain.xaxis.set_major_formatter(FuncFormatter(lambda value, _: fmt_int(value)))
    ax_chain.set_xlabel("产品当量 (m³/周)", labelpad=17, fontsize=20)
    ax_chain.tick_params(axis="both", labelsize=17)
    ax_chain.grid(color=GRID, linestyle="--", linewidth=0.7, alpha=0.82)
    ax_chain.set_axisbelow(True)

    labels = ["平均损耗规划", "低损耗转运执行"]
    compare_y = np.arange(len(labels))
    ax_compare.axvline(P0, ls=(0, (5, 4)), c=RED, lw=1.15)
    ax_compare.hlines(compare_y[1], P0, actual_received, color=GREEN,
                      linewidth=2.7, zorder=2)
    ax_compare.scatter(actual_received, 1, s=155, color=GREEN, edgecolor="white",
                       linewidth=1.2, zorder=3)
    ax_compare.scatter(planning_received, 0, s=145, facecolor="white", edgecolor=GRAY,
                       linewidth=1.3, zorder=3)
    ax_compare.set_yticks(compare_y, labels)
    ax_compare.set_ylim(-0.65, 1.75)
    ax_compare.set_xlim(28_100, 28_500)
    ax_compare.xaxis.set_major_locator(MultipleLocator(100))
    ax_compare.xaxis.set_major_formatter(FuncFormatter(lambda value, _: fmt_int(value)))
    ax_compare.set_xlabel("接收产品当量 (m³/周)", labelpad=17, fontsize=20)
    ax_compare.tick_params(axis="both", labelsize=17)
    ax_compare.grid(color=GRID, linestyle="--", linewidth=0.7, alpha=0.82)
    ax_compare.set_axisbelow(True)
    ax_compare.text(planning_received + 14, 0, fmt_1(planning_received), va="center",
                    ha="left", color=GRAY, fontsize=17)
    ax_compare.text(actual_received, 0.84, fmt_1(actual_received), va="center",
                    ha="center", color=GREEN, fontsize=17)
    ax_compare.text(P0 + 12, 1.60, "满产线 28 200", color=RED, ha="left",
                    va="center", fontsize=17)
    bracket_y = 1.16
    bracket_left = P0 + 125
    ax_compare.hlines(bracket_y, bracket_left, actual_received, color=GREEN,
                      linestyle=(0, (4, 3)), linewidth=1.1)
    ax_compare.vlines([bracket_left, actual_received], bracket_y - 0.055, bracket_y,
                      color=GREEN, linestyle=(0, (4, 3)), linewidth=1.1)
    ax_compare.text((bracket_left + actual_received) / 2, 1.25,
                    f"执行余量  +{fmt_1(actual_received - P0)}", color=GREEN,
                    ha="center", va="bottom", fontsize=17)

    save_fig(fig, "q2_compensatory_ordering")


def fig_transporter_allocation(plan, data):
    transport = data["transporter_figure"]
    actual_loss_rate = float(plan["actual_loss_rate"])
    transport = transport.copy()
    transport["weekly_load_m3"] = transport["volume_24w_m3"] / 24
    transport = transport.sort_values(["loss_rate_pct", "transporter"], ignore_index=True)
    transport["active"] = transport["status"].eq("active")

    y = np.arange(len(transport))
    active = transport["active"].to_numpy(bool)
    load = transport["weekly_load_m3"].to_numpy(float)
    loss = transport["loss_rate_pct"].to_numpy(float)

    template_blue = "#0051B1"
    template_light_grey = "#C8C9CE"
    template_muted = "#8A8F99"
    template_grid = "#B8B8B8"
    colors = np.where(active, template_blue, template_light_grey)
    fig, (ax_load, ax_loss) = plt.subplots(1, 2, figsize=(14.25, 8.0), sharey=True,
                                           gridspec_kw={"width_ratios": [1.0, 1.14]})
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.15, top=0.88, wspace=0.085)

    bars = ax_load.barh(y, load, height=0.62, color=colors, edgecolor="none")
    ax_load.set_xlim(0, 8_000)
    ax_load.xaxis.set_major_locator(MultipleLocator(2_000))
    ax_load.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", " ")))
    ax_load.set_yticks(y, transport["transporter"], fontsize=20)
    ax_load.invert_yaxis()
    ax_load.set_xlabel("周均承运量（m³/周）", fontsize=20, labelpad=16)
    ax_load.set_title("转运负载与容量校验", fontsize=25, pad=20)
    ax_load.tick_params(axis="x", labelsize=18, width=1.25, length=7, pad=8)
    ax_load.tick_params(axis="y", width=0, pad=20)
    for s in ("top", "left"):
        ax_load.spines[s].set_color(template_grid)
        ax_load.spines[s].set_linewidth(0.9)
    ax_load.spines["right"].set_color("#6E6E6E")
    ax_load.spines["right"].set_linewidth(1.1)
    ax_load.spines["right"].set_linestyle((0, (6, 4)))
    ax_load.spines["bottom"].set_linewidth(1.1)
    for bar, value, is_active in zip(bars, load, active):
        y_center = bar.get_y() + bar.get_height() / 2
        if is_active:
            ax_load.text(value + 240, y_center, fmt_1(value), va="center", ha="left",
                         fontsize=19, color="black", clip_on=False)
        else:
            ax_load.text(240, y_center, "未使用", va="center", ha="left",
                         fontsize=19, color=template_muted)

    ax_loss.hlines(y, 0.0, loss, color=colors, linewidth=2.4)
    ax_loss.scatter(loss, y, s=145, color=colors, edgecolors="none", zorder=3)
    ax_loss.axvline(actual_loss_rate, color="#80AEE3", linewidth=1.4,
                    linestyle=(0, (6, 3)), zorder=0)
    ax_loss.set_xlim(0, 3.35)
    ax_loss.xaxis.set_major_locator(MultipleLocator(0.5))
    ax_loss.set_xlabel("活跃周平均损耗率（%）", fontsize=20, labelpad=16)
    ax_loss.set_title("历史损耗梯度", fontsize=25, pad=20)
    ax_loss.tick_params(axis="x", labelsize=18, width=1.25, length=7, pad=8)
    ax_loss.tick_params(axis="y", left=False, labelleft=False)
    for s in ("top", "left"):
        ax_loss.spines[s].set_color(template_grid)
        ax_loss.spines[s].set_linewidth(0.9)
    ax_loss.spines["right"].set_visible(False)
    ax_loss.spines["bottom"].set_linewidth(1.1)
    for yi, value in zip(y, loss):
        ax_loss.text(value + 0.16, yi, f"{value:.3f}%", va="center", ha="left",
                     fontsize=19, color="black", clip_on=False)

    save_fig(fig, "q2_transporter_allocation")


def fig_phi_sensitivity(data):
    plot_data = data["plot_data"]
    phi = data["phi_figure"]
    phi = phi.sort_values("delta_pct")
    beta_rows = [(float(mult), float(count))
                 for mult, count in plot_data["fig6_over_sens"].items()]
    beta = pd.DataFrame(beta_rows, columns=["beta", "minimum_count"]).sort_values("beta")

    fig, (ax_phi, ax_beta) = plt.subplots(1, 2, figsize=(18, 20 / 3))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.15, top=0.90, wspace=0.18)

    x = phi["delta_pct"].to_numpy(float)
    y = phi["full_production_equivalent_m3"].to_numpy(float)
    feasible = y >= P0
    ax_phi.axhspan(24_500, P0, color=RED, alpha=0.06)
    ax_phi.axhline(P0, ls="--", c=RED, lw=1.2)
    ax_phi.plot(x, y, lw=1.6, color=BLUE, zorder=2)
    ax_phi.scatter(x, y, s=75, color=np.where(feasible, BLUE, RED), edgecolor="white",
                   linewidth=0.8, zorder=3)
    ax_phi.set_xlim(-10.5, 11.3)
    ax_phi.set_ylim(25_000, 32_000)
    ax_phi.set_xticks(x, [f"{value:+.0f}%" if value else "0%" for value in x])
    ax_phi.yaxis.set_major_locator(MultipleLocator(1_000))
    ax_phi.yaxis.set_major_formatter(FuncFormatter(lambda value, _: fmt_int(value)))
    ax_phi.set_xlabel("履约率整体变化", labelpad=17, fontsize=20)
    ax_phi.set_ylabel("最大可接收产品当量 (m³/周)", labelpad=17, fontsize=20)
    ax_phi.tick_params(axis="both", labelsize=20)
    ax_phi.grid(color=GRID, linestyle="--", linewidth=0.7, alpha=0.82, axis="y")
    ax_phi.set_axisbelow(True)
    nominal = phi.loc[phi["delta_pct"].eq(0)].iloc[0]
    ax_phi.annotate(f"名义余量 +{fmt_int(nominal['full_production_equivalent_m3'] - P0)}",
                    xy=(0, nominal["full_production_equivalent_m3"]), xytext=(2.55, 28_900),
                    arrowprops=dict(arrowstyle="->", color=GRAY, lw=1),
                    color=BLUE, fontsize=18, ha="left")
    ax_phi.text(11.0, P0 + 150, "满产线 28 200", color=RED, ha="right",
                va="bottom", fontsize=17)
    ax_phi.text(-10.9, 25_260, "容量不足区", color=RED, alpha=0.82, ha="left",
                va="bottom", fontsize=17)

    ax_beta.plot(beta["beta"], beta["minimum_count"], lw=1.6, color=BLUE,
                 marker="o", markersize=8)
    selected = beta["beta"].eq(1.20)
    ax_beta.scatter(beta.loc[selected, "beta"], beta.loc[selected, "minimum_count"], s=185,
                    color=RED, edgecolor="white", linewidth=0.8, zorder=3)
    ax_beta.set_xlim(1.05, 1.45)
    ax_beta.set_ylim(10, 51)
    ax_beta.xaxis.set_major_locator(MultipleLocator(0.05))
    ax_beta.yaxis.set_major_locator(MultipleLocator(5))
    ax_beta.set_xlabel("超订补缺系数 mult", labelpad=17, fontsize=20)
    ax_beta.set_ylabel("最少供应商数", labelpad=17, fontsize=20)
    ax_beta.tick_params(axis="both", labelsize=20)
    ax_beta.grid(color=GRID, linestyle="--", linewidth=0.7, alpha=0.82, axis="y")
    ax_beta.set_axisbelow(True)
    line_handle = plt.Line2D([], [], color=BLUE, marker="o", linewidth=1.6,
                             markersize=8, label="最少供应商数")
    selected_handle = plt.Line2D([], [], color=RED, marker="o", linestyle="None",
                                 markersize=9, label="推荐取值（1.20，27 家）")
    ax_beta.legend(handles=[line_handle, selected_handle], loc="upper right", fontsize=16,
                   frameon=True, fancybox=True, framealpha=0.95, edgecolor="#c9c9c9",
                   borderpad=1.1, labelspacing=1.25, handlelength=2.2)
    ax_beta.annotate("mult=1.20，27 家",
                     xy=(1.20, float(beta.loc[selected, "minimum_count"].iloc[0])),
                     xytext=(1.212, 30.9),
                     arrowprops=dict(arrowstyle="->", color=GRAY, lw=1),
                     color=INK, fontsize=17, ha="left")

    save_fig(fig, "q2_phi_sensitivity")


def main():
    configure_style()
    data = load_inputs()
    plan = derive_plan(data)
    fig_compensatory_ordering(plan, data)
    fig_transporter_allocation(plan, data)
    fig_phi_sensitivity(data)
    print(json.dumps({
        "order_pe": round(float(plan["order_pe"]), 3),
        "supply_pe": round(float(plan["supply_pe"]), 3),
        "planning_received_pe": round(float(plan["planning_received_pe"]), 3),
        "actual_received_pe": round(float(plan["actual_received_pe"]), 3),
        "actual_loss_rate_pct": round(float(plan["actual_loss_rate"]), 6),
        "output_dir": str(OUT.resolve()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
