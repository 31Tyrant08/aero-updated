"""Generate six publication-quality Chapter 4 figures directly from verified JSON outputs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_DIR = PROJECT_ROOT / "experiments" / "evaluation"
DEFAULT_OUT_DIR = PROJECT_ROOT / "docs" / "figures"

METHOD_LABELS = {
    "STANDARD_RAG": "Standard RAG",
    "BUDGET_MATCHED": "Budget-Matched",
    "GREEDY_AEOS": "Greedy AEOS",
    "EXACT_AEOS": "Exact AEOS",
    "BEAM_AEOS": "Beam AEOS",
    "SWAP_AEOS": "Swap AEOS",
    "SENTENCE_AEOS": "Sentence AEOS",
    "COVERAGE_AEOS": "Coverage AEOS",
}

METHOD_MULTILINE = {
    "STANDARD_RAG": "Standard\nRAG",
    "BUDGET_MATCHED": "Budget-\nMatched",
    "GREEDY_AEOS": "Greedy\nAEOS",
    "EXACT_AEOS": "Exact\nAEOS",
    "BEAM_AEOS": "Beam\nAEOS",
    "SWAP_AEOS": "Swap\nAEOS",
    "SENTENCE_AEOS": "Sentence\nAEOS",
    "COVERAGE_AEOS": "Coverage\nAEOS",
}

METHOD_COLORS = {
    "STANDARD_RAG": "#5B6770",
    "BUDGET_MATCHED": "#009E73",
    "GREEDY_AEOS": "#0072B2",
    "EXACT_AEOS": "#332288",
    "BEAM_AEOS": "#E69F00",
    "SWAP_AEOS": "#56B4E9",
    "SENTENCE_AEOS": "#D55E00",
    "COVERAGE_AEOS": "#CC79A7",
}

METHOD_MARKERS = {
    "STANDARD_RAG": "s",
    "BUDGET_MATCHED": "D",
    "GREEDY_AEOS": "o",
    "EXACT_AEOS": "^",
    "BEAM_AEOS": "v",
    "SWAP_AEOS": "P",
    "SENTENCE_AEOS": "*",
    "COVERAGE_AEOS": "X",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "semibold",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.2,
            "figure.titlesize": 13,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.9,
            "grid.color": "#D9DDE2",
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.16,
        }
    )


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing required evaluation JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)
    return png_path, svg_path


def generate_fig_4_1(eval_dir: Path, out_dir: Path) -> tuple[Path, Path]:
    """Fig 4.1: Downstream Qwen3 QA Performance (N=150)."""
    src_path = eval_dir / "step4_llm_150_qwen3.json"
    data = _load_json(src_path)
    n_q = int(data["num_questions"])
    methods = list(data["methods"])
    stats = data["statistics"]
    llm_model = data["llm_settings"]["model"]
    max_words = data["max_words"]
    top_k = data["top_k"]

    em_vals = [float(stats[m]["average_exact_match"]) for m in methods]
    f1_vals = [float(stats[m]["average_token_f1"]) for m in methods]
    words_vals = [float(stats[m]["average_selected_words"]) for m in methods]

    x = np.arange(len(methods))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    bars_em = ax.bar(
        x - width / 2,
        em_vals,
        width,
        label="Exact Match (EM)",
        color="#2B5C8F",
        edgecolor="#1D3E61",
        linewidth=0.7,
        zorder=3,
    )
    bars_f1 = ax.bar(
        x + width / 2,
        f1_vals,
        width,
        label="Token F1",
        color="#E08B3C",
        edgecolor="#9B591B",
        linewidth=0.7,
        zorder=3,
    )

    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(0.0, 0.54)
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{METHOD_LABELS[m]}\n({w:.1f} words)" for m, w in zip(methods, words_vals)]
    )

    for bar in bars_em:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.008,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color="#1A2C42",
        )
    for bar in bars_f1:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.008,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color="#6E3B0C",
        )

    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)
    ax.set_title(
        f"Downstream QA Performance Across Selection Methods (N={n_q})",
        pad=14,
    )
    fig.text(
        0.5,
        -0.02,
        f"Source: step4_llm_150_qwen3.json | Model: {llm_model} (temp=0), top_k={top_k}, B={max_words} words, lambda=0.25",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.tight_layout()
    return _save_both(fig, out_dir, "fig_4_1_qa_performance")


def generate_fig_4_2(eval_dir: Path, out_dir: Path) -> tuple[Path, Path]:
    """Fig 4.2: Sentence Evidence & Joint Multi-Hop Support Across All 8 Methods (N=150)."""
    src_path = eval_dir / "step4_selection_150.json"
    data = _load_json(src_path)
    n_q = int(data["num_questions"])
    stats = data["statistics"]
    methods = list(stats.keys())
    max_words = data["max_words"]
    top_k = data["top_k"]

    evp = [float(stats[m]["average_evidence_precision"]) for m in methods]
    evr = [float(stats[m]["average_evidence_recall"]) for m in methods]
    evf1 = [float(stats[m]["average_evidence_f1"]) for m in methods]
    pair_rec = [float(stats[m]["average_supporting_pair_recall"]) for m in methods]
    para_rec = [float(stats[m]["average_supporting_paragraph_recall"]) for m in methods]

    x = np.arange(len(methods))
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(11.4, 7.8), sharex=True, gridspec_kw={"hspace": 0.24}
    )

    # Panel A: Sentence-level Evidence Precision, Recall, F1
    w1 = 0.25
    b1 = ax_top.bar(x - w1, evp, w1, label="Evidence Precision", color="#4C78A8", zorder=3)
    b2 = ax_top.bar(x, evr, w1, label="Evidence Recall", color="#54A24B", zorder=3)
    b3 = ax_top.bar(x + w1, evf1, w1, label="Evidence F1", color="#E45756", zorder=3)
    ax_top.grid(axis="y", zorder=0)
    ax_top.set_ylim(0.0, 0.92)
    ax_top.set_ylabel("Sentence-Level Score")
    ax_top.set_title("(a) Sentence-Level Evidence Precision, Recall, and F1", loc="left", pad=8)
    ax_top.legend(loc="upper right", ncol=3, frameon=True, facecolor="white")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_top.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                rotation=90,
            )

    # Panel B: Joint Multi-Hop Support Recall
    w2 = 0.34
    b4 = ax_bot.bar(
        x - w2 / 2,
        pair_rec,
        w2,
        label="Supporting-Pair Recall (sentence-complete)",
        color="#2B5C8F",
        zorder=3,
    )
    b5 = ax_bot.bar(
        x + w2 / 2,
        para_rec,
        w2,
        label="Supporting-Paragraph Recall (paragraph-complete)",
        color="#72B7B2",
        zorder=3,
    )
    ceiling = float(stats["STANDARD_RAG"]["average_supporting_pair_recall"])
    ax_bot.axhline(
        ceiling,
        color="#555555",
        linestyle=":",
        linewidth=1.2,
        label=f"Retrieval Ceiling (Standard RAG PairRec = {ceiling:.3f})",
        zorder=2,
    )
    ax_bot.grid(axis="y", zorder=0)
    ax_bot.set_ylim(0.0, 0.76)
    ax_bot.set_ylabel("Joint Recall")
    ax_bot.set_title("(b) Joint Multi-Hop Supporting-Pair and Supporting-Paragraph Recall", loc="left", pad=8)
    ax_bot.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.6)
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels([METHOD_MULTILINE[m] for m in methods])

    for bars in (b4, b5):
        for bar in bars:
            h = bar.get_height()
            ax_bot.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )

    fig.suptitle(
        f"Evidence Selection Quality Across All Eight Methods (HotpotQA Stratified, N={n_q})",
        y=0.985,
    )
    fig.text(
        0.5,
        0.005,
        f"Source: step4_selection_150.json | Shared top_k={top_k} pools, B={max_words}, lambda=0.25, beam_width=4, gamma=0.25",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.11, hspace=0.28)
    return _save_both(fig, out_dir, "fig_4_2_evidence_performance")


def generate_fig_4_3(eval_dir: Path, out_dir: Path) -> tuple[Path, Path]:
    """Fig 4.3: Search Optimizer Scaling Across K = 5, 8, 10 (N=50)."""
    src_path = eval_dir / "search_gap_scaling_50.json"
    data = _load_json(src_path)
    n_q = int(data["num_questions"])
    k_vals = [int(k) for k in data["k_values"]]
    stats_by_k = data["statistics_by_k"]
    max_words = data["max_words"]
    lam = data["redundancy_weight"]
    beam_w = data["beam_width"]

    optimizers = ["GREEDY_AEOS", "SWAP_AEOS", "BEAM_AEOS", "EXACT_AEOS"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.8))

    for m in optimizers:
        match_rates = [float(stats_by_k[str(k)][m]["exact_set_match_rate"]) for k in k_vals]
        gaps = [float(stats_by_k[str(k)][m]["average_utility_gap_vs_exact"]) for k in k_vals]
        latencies = [float(stats_by_k[str(k)][m]["average_selection_latency_seconds"]) for k in k_vals]
        lbl = f"{METHOD_LABELS[m]} (W={beam_w})" if m == "BEAM_AEOS" else METHOD_LABELS[m]
        kw = dict(
            color=METHOD_COLORS[m],
            marker=METHOD_MARKERS[m],
            linewidth=2.0,
            markersize=6.5,
            label=lbl,
        )
        ax1.plot(k_vals, match_rates, **kw)
        ax2.plot(k_vals, gaps, **kw)
        ax3.plot(k_vals, latencies, **kw)

    # Panel A
    ax1.set_title("(a) Exact-Set Match Rate", pad=8)
    ax1.set_xlabel("Candidate Pool Size (K)")
    ax1.set_ylabel("Exact-Set Match Rate")
    ax1.set_xticks(k_vals)
    ax1.set_xlim(4.3, 10.7)
    ax1.set_ylim(0.45, 1.07)
    ax1.grid(True, axis="y")
    for k in k_vals:
        g_val = float(stats_by_k[str(k)]["GREEDY_AEOS"]["exact_set_match_rate"])
        ax1.annotate(
            f"{g_val:.2f}",
            (k, g_val),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            fontsize=8.2,
            color=METHOD_COLORS["GREEDY_AEOS"],
        )
        b_val = float(stats_by_k[str(k)]["BEAM_AEOS"]["exact_set_match_rate"])
        if k > 5:
            ax1.annotate(
                f"{b_val:.2f}",
                (k, b_val),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8.2,
                color="#B87600",
            )

    # Panel B
    ax2.set_title("(b) Mean Utility Gap vs. Exact", pad=8)
    ax2.set_xlabel("Candidate Pool Size (K)")
    ax2.set_ylabel("Utility Gap (U_exact - U_alg)")
    ax2.set_xticks(k_vals)
    ax2.set_xlim(4.3, 10.7)
    ax2.set_ylim(-0.002, 0.034)
    ax2.grid(True, axis="y")
    for k in k_vals:
        g_gap = float(stats_by_k[str(k)]["GREEDY_AEOS"]["average_utility_gap_vs_exact"])
        dx = 6 if k == 5 else 0
        ax2.annotate(
            f"{g_gap:.4f}",
            (k, g_gap),
            textcoords="offset points",
            xytext=(dx, 7),
            ha="center",
            fontsize=8.0,
            color=METHOD_COLORS["GREEDY_AEOS"],
        )

    # Panel C: Log latency
    ax3.set_title("(c) Mean Selection Latency (Log Scale)", pad=8)
    ax3.set_xlabel("Candidate Pool Size (K)")
    ax3.set_ylabel("Latency (seconds, log scale)")
    ax3.set_xticks(k_vals)
    ax3.set_xlim(4.3, 10.7)
    ax3.set_yscale("log")
    ax3.set_ylim(8e-5, 2.8e-2)
    ax3.grid(True, which="both", axis="y", alpha=0.6)
    for k in k_vals:
        ex_lat = float(stats_by_k[str(k)]["EXACT_AEOS"]["average_selection_latency_seconds"])
        dx = 8 if k == 5 else (-6 if k == 10 else 0)
        ax3.annotate(
            f"{ex_lat*1000:.2f}ms",
            (k, ex_lat),
            textcoords="offset points",
            xytext=(dx, 8),
            ha="center",
            fontsize=8.0,
            color=METHOD_COLORS["EXACT_AEOS"],
        )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=4,
        frameon=True,
        facecolor="white",
    )
    fig.suptitle(
        f"Search Optimizer Scaling Relative to Exact AEOS Across K = 5, 8, 10 (N={n_q})",
        y=0.985,
    )
    fig.text(
        0.5,
        0.005,
        f"Source: search_gap_scaling_50.json | B={max_words} words, lambda={lam}, beam_width={beam_w}",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.77, bottom=0.14, wspace=0.27)
    return _save_both(fig, out_dir, "fig_4_3_search_optimizer_scaling")


def generate_fig_4_4(eval_dir: Path, out_dir: Path) -> tuple[Path, Path]:
    """Fig 4.4: Redundancy Weight (Lambda) Sensitivity Analysis (N=50)."""
    src_path = eval_dir / "lambda_sensitivity_50.json"
    data = _load_json(src_path)
    n_q = int(data["num_questions"])
    lambdas = [float(x) for x in data["lambdas"]]
    lam_keys = [str(x) for x in data["lambdas"]]
    by_lam = data["statistics"]["by_lambda"]
    bm = data["statistics"]["BUDGET_MATCHED"]
    max_words = data["max_words"]
    top_k = data["top_k"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.3))

    # Panel A: Evidence P / R / F1
    metric_specs = [
        ("average_evidence_recall", "Evidence Recall", "#54A24B", (0.29, 0.722)),
        ("average_evidence_f1", "Evidence F1", "#E45756", (0.29, 0.281)),
        ("average_evidence_precision", "Evidence Precision", "#4C78A8", (0.29, 0.133)),
    ]
    for metric_key, metric_label, color, (lbl_x, lbl_y) in metric_specs:
        gr_y = [float(by_lam[lk]["GREEDY_AEOS"][metric_key]) for lk in lam_keys]
        ex_y = [float(by_lam[lk]["EXACT_AEOS"][metric_key]) for lk in lam_keys]
        bm_y = float(bm[metric_key])
        ax1.plot(lambdas, gr_y, color=color, marker="o", linestyle="-", linewidth=2.0, markersize=6, label=f"Greedy {metric_label}")
        ax1.plot(lambdas, ex_y, color=color, marker="s", linestyle="--", linewidth=1.6, markersize=5, label=f"Exact {metric_label}")
        ax1.axhline(bm_y, color=color, linestyle=":", linewidth=1.3, alpha=0.85)
        ax1.text(lbl_x, lbl_y, f"BM {metric_label.split()[-1]}={bm_y:.3f}", fontsize=8.0, color=color, fontweight="semibold")

    ax1.set_title("(a) Evidence Precision, Recall, and F1 vs. Lambda", pad=8)
    ax1.set_xlabel("Redundancy Weight (lambda)")
    ax1.set_ylabel("Evidence Score")
    ax1.set_xticks(lambdas)
    ax1.set_xlim(-0.04, 0.54)
    ax1.set_ylim(0.10, 0.80)
    ax1.grid(True, axis="y")
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.51), fontsize=7.9, ncol=2, frameon=True, facecolor="white", framealpha=0.94)

    # Panel B: Context Reduction (%)
    gr_red = [float(by_lam[lk]["GREEDY_AEOS"]["average_reduction_percentage"]) for lk in lam_keys]
    ex_red = [float(by_lam[lk]["EXACT_AEOS"]["average_reduction_percentage"]) for lk in lam_keys]
    bm_red = float(bm["average_reduction_percentage"])

    ax2.plot(lambdas, gr_red, color=METHOD_COLORS["GREEDY_AEOS"], marker="o", linestyle="-", linewidth=2.1, markersize=6.5, label="Greedy AEOS")
    ax2.plot(lambdas, ex_red, color=METHOD_COLORS["EXACT_AEOS"], marker="s", linestyle="--", linewidth=1.9, markersize=6.0, label="Exact AEOS")
    ax2.axhline(bm_red, color=METHOD_COLORS["BUDGET_MATCHED"], linestyle=":", linewidth=1.7, label=f"Budget-Matched ({bm_red:.1f}%)")

    for lv, gv, ev in zip(lambdas, gr_red, ex_red):
        g_dy = -14 if lv == 0.25 else 8
        g_dx = 4 if lv == 0.0 else (-12 if lv == 0.5 else 0)
        ax2.annotate(f"{gv:.1f}%", (lv, gv), textcoords="offset points", xytext=(g_dx, g_dy), ha="center", fontsize=8.2, color=METHOD_COLORS["GREEDY_AEOS"])
        if abs(gv - ev) > 0.25:
            e_dy = 12 if lv == 0.25 else -14
            e_dx = -18 if lv == 0.25 else 14
            ax2.annotate(f"{ev:.1f}%", (lv, ev), textcoords="offset points", xytext=(e_dx, e_dy), ha="center", fontsize=8.2, color=METHOD_COLORS["EXACT_AEOS"])

    ax2.set_title("(b) Context Word Reduction (%) vs. Lambda", pad=8)
    ax2.set_xlabel("Redundancy Weight (lambda)")
    ax2.set_ylabel("Context Reduction (%)")
    ax2.set_xticks(lambdas)
    ax2.set_xlim(-0.04, 0.54)
    ax2.set_ylim(18.0, 50.0)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", frameon=True, facecolor="white")

    fig.suptitle(
        f"Sensitivity to Redundancy Weight Lambda (Selection-Only, N={n_q})",
        y=0.985,
    )
    fig.text(
        0.5,
        0.005,
        f"Source: lambda_sensitivity_50.json | Shared top_k={top_k} pools, B={max_words} words, dotted lines = Budget-Matched baseline",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.14, wspace=0.20)
    return _save_both(fig, out_dir, "fig_4_4_lambda_sensitivity")


def generate_fig_4_5(eval_dir: Path, out_dir: Path) -> tuple[Path, Path]:
    """Fig 4.5: Objective-Gap Trade-Off Scatter Plot (N=150)."""
    src_path = eval_dir / "step4_selection_150.json"
    data = _load_json(src_path)
    n_q = int(data["num_questions"])
    stats = data["statistics"]
    methods = list(stats.keys())
    max_words = data["max_words"]
    top_k = data["top_k"]

    fig, ax = plt.subplots(figsize=(10.6, 6.6))

    ceiling = float(stats["STANDARD_RAG"]["average_supporting_pair_recall"])
    ax.axhline(ceiling, color="#777777", linestyle=":", linewidth=1.2, zorder=1)
    ax.text(
        18.0,
        ceiling + 0.007,
        f"Dense Retrieval Ceiling (Standard RAG PairRec = {ceiling:.3f})",
        fontsize=8.6,
        color="#555555",
    )

    ax.axvspan(22.8, 26.8, color="#EEF3F7", alpha=0.75, zorder=0)
    ax.text(
        24.8,
        0.556,
        "Chunk-Level B=240 Cluster\n(~24–25% word reduction)",
        ha="center",
        fontsize=8.3,
        color="#3B4D5E",
        style="italic",
    )

    for m in methods:
        red = float(stats[m]["average_reduction_percentage"])
        pair_rec = float(stats[m]["average_supporting_pair_recall"])
        size = 220 if m == "SENTENCE_AEOS" else 115
        ax.scatter(
            red,
            pair_rec,
            s=size,
            color=METHOD_COLORS[m],
            marker=METHOD_MARKERS[m],
            edgecolor="#222222",
            linewidth=0.8,
            zorder=4,
        )

    # Radial non-overlapping box positions in data coordinates (x, y) around the points
    # Exact AEOS and Beam AEOS occupy identical coordinates (25.22%, 0.4800)
    box_coords = {
        "STANDARD_RAG": (2.2, 0.550),
        "COVERAGE_AEOS": (4.0, 0.514),
        "BUDGET_MATCHED": (4.0, 0.468),
        "GREEDY_AEOS": (4.0, 0.422),
        "EXACT_AEOS": (30.2, 0.506),
        "SWAP_AEOS": (30.2, 0.440),
        "SENTENCE_AEOS": (39.5, 0.376),
    }

    for m in methods:
        if m == "BEAM_AEOS":
            continue
        red = float(stats[m]["average_reduction_percentage"])
        pair_rec = float(stats[m]["average_supporting_pair_recall"])
        evf1 = float(stats[m]["average_evidence_f1"])
        if m == "EXACT_AEOS":
            b_red = float(stats["BEAM_AEOS"]["average_reduction_percentage"])
            b_pair = float(stats["BEAM_AEOS"]["average_supporting_pair_recall"])
            b_evf1 = float(stats["BEAM_AEOS"]["average_evidence_f1"])
            txt = f"Exact & Beam AEOS\n(Red={b_red:.1f}%, Pair={b_pair:.3f}, EvF1={b_evf1:.3f})"
            color = METHOD_COLORS["EXACT_AEOS"]
        else:
            txt = f"{METHOD_LABELS[m]}\n(Red={red:.1f}%, Pair={pair_rec:.3f}, EvF1={evf1:.3f})"
            color = METHOD_COLORS[m]
        tx, ty = box_coords[m]
        ax.annotate(
            txt,
            xy=(red, pair_rec),
            xytext=(tx, ty),
            fontsize=8.2,
            color=color,
            fontweight="semibold" if m == "SENTENCE_AEOS" else "normal",
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.85, shrinkA=0, shrinkB=5),
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CCCCCC", alpha=0.95),
            zorder=5,
        )

    s_red = float(stats["SENTENCE_AEOS"]["average_reduction_percentage"])
    s_pair = float(stats["SENTENCE_AEOS"]["average_supporting_pair_recall"])
    s_evf1 = float(stats["SENTENCE_AEOS"]["average_evidence_f1"])
    g_evf1 = float(stats["GREEDY_AEOS"]["average_evidence_f1"])
    g_pair = float(stats["GREEDY_AEOS"]["average_supporting_pair_recall"])
    ax.annotate(
        f"Precision–Completeness Trade-Off:\n"
        f"+{s_evf1 - g_evf1:.3f} EvF1 vs. Greedy,\n"
        f"but {s_pair - g_pair:+.3f} Supporting-Pair Recall",
        xy=(s_red, s_pair),
        xytext=(29.0, 0.302),
        fontsize=8.5,
        color="#8F3B00",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF4EC", ec="#D55E00", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.2),
        zorder=5,
    )

    ax.set_xlim(-2.5, 58.5)
    ax.set_ylim(0.28, 0.625)
    ax.grid(True, alpha=0.6)
    ax.set_xlabel("Context Reduction (%)")
    ax.set_ylabel("Supporting-Pair Recall (Sentence-Complete)")
    ax.set_title(
        f"Compression vs. Multi-Hop Completeness Trade-Off Across All Eight Methods (N={n_q})",
        pad=12,
    )
    fig.text(
        0.5,
        0.01,
        f"Source: step4_selection_150.json | Shared top_k={top_k} pools, B={max_words}, lambda=0.25, beam_width=4, gamma=0.25",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.11)
    return _save_both(fig, out_dir, "fig_4_5_objective_tradeoff")


def generate_fig_4_6(eval_dir: Path, out_dir: Path) -> tuple[Path, Path]:
    """Fig 4.6: Bridge vs. Comparison Question Performance (N=150)."""
    src_path = eval_dir / "step4_llm_150_qwen3.json"
    data = _load_json(src_path)
    methods = list(data["methods"])
    by_type = data["statistics_by_question_type"]
    llm_model = data["llm_settings"]["model"]
    max_words = data["max_words"]
    top_k = data["top_k"]

    bridge = by_type["bridge"]
    comp = by_type["comparison"]
    n_bridge = int(next(iter(bridge.values()))["count"])
    n_comp = int(next(iter(comp.values()))["count"])

    fig, (ax_b, ax_c) = plt.subplots(1, 2, figsize=(13.8, 5.5), sharey=True)
    x = np.arange(len(methods))
    width = 0.25

    for ax, group_stats, title in (
        (ax_b, bridge, f"(a) Bridge Questions (n = {n_bridge})"),
        (ax_c, comp, f"(b) Comparison Questions (n = {n_comp})"),
    ):
        em = [float(group_stats[m]["average_exact_match"]) for m in methods]
        f1 = [float(group_stats[m]["average_token_f1"]) for m in methods]
        pair = [float(group_stats[m]["average_supporting_pair_recall"]) for m in methods]

        b_em = ax.bar(x - width, em, width, label="Exact Match (EM)", color="#2B5C8F", zorder=3)
        b_f1 = ax.bar(x, f1, width, label="Token F1", color="#E08B3C", zorder=3)
        b_pr = ax.bar(x + width, pair, width, label="Supporting-Pair Recall", color="#54A24B", zorder=3)

        ax.grid(axis="y", zorder=0)
        ax.set_title(title, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_MULTILINE[m] for m in methods])
        for bars in (b_em, b_f1, b_pr):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.012,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.9,
                    rotation=90,
                )

    ax_b.set_ylim(0.0, 0.96)
    ax_b.set_ylabel("Score")
    handles, labels = ax_b.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=3,
        frameon=True,
        facecolor="white",
    )
    fig.suptitle(
        f"Bridge vs. Comparison Question Performance Under Qwen3-4B (N = {n_bridge + n_comp})",
        y=0.985,
    )
    fig.text(
        0.5,
        0.005,
        f"Source: step4_llm_150_qwen3.json | Model: {llm_model} (temp=0), top_k={top_k}, B={max_words}, lambda=0.25",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.86])
    return _save_both(fig, out_dir, "fig_4_6_question_type_performance")


def generate_all_figures(eval_dir: Path = DEFAULT_EVAL_DIR, out_dir: Path = DEFAULT_OUT_DIR) -> list[tuple[Path, Path]]:
    _configure_style()
    return [
        generate_fig_4_1(eval_dir, out_dir),
        generate_fig_4_2(eval_dir, out_dir),
        generate_fig_4_3(eval_dir, out_dir),
        generate_fig_4_4(eval_dir, out_dir),
        generate_fig_4_5(eval_dir, out_dir),
        generate_fig_4_6(eval_dir, out_dir),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Chapter 4 research figures (PNG 300 DPI + SVG).")
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    outputs = generate_all_figures(args.eval_dir, args.out_dir)
    for png_path, svg_path in outputs:
        print(f"Generated: {png_path} | {svg_path}")


if __name__ == "__main__":
    main()
