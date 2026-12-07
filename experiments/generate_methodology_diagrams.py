"""Generate five Chapter 3 methodology and architecture diagrams (300 DPI PNG + SVG)."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = PROJECT_ROOT / "docs" / "figures"

PALETTE = {
    "slate_fill": "#F2F4F7",
    "slate_edge": "#4B5563",
    "blue_fill": "#EAF2FB",
    "blue_edge": "#2B5C8F",
    "teal_fill": "#E8F6F3",
    "teal_edge": "#1F7A6B",
    "amber_fill": "#FEF5E7",
    "amber_edge": "#B9770E",
    "coral_fill": "#FDEDEC",
    "coral_edge": "#A93226",
    "purple_fill": "#F4ECF7",
    "purple_edge": "#6C3483",
    "text_dark": "#1F2937",
    "text_muted": "#4B5563",
    "arrow": "#374151",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.16,
        }
    )


def _new_canvas(figsize: tuple[float, float], xlim: tuple[float, float], ylim: tuple[float, float]):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def _draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fill: str = "#F8FAFC",
    edge: str = "#334155",
    title_size: float = 9.5,
    sub_size: float = 7.8,
    lw: float = 1.25,
    rounding: float = 0.26,
    zorder: int = 3,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.05,rounding_size={rounding}",
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    cy = y + h / 2.0
    if subtitle:
        title_lines = title.count("\n") + 1
        sub_lines = subtitle.count("\n") + 1
        frac = min(0.32, 0.14 + 0.045 * sub_lines - 0.02 * (title_lines - 1))
        ax.text(
            cx,
            cy + h * frac,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=PALETTE["text_dark"],
            linespacing=1.15,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            cy - h * (0.34 - frac * 0.45),
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=PALETTE["text_muted"],
            linespacing=1.25,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            cx,
            cy,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=PALETTE["text_dark"],
            zorder=zorder + 1,
        )
    return patch


def _draw_diamond(
    ax,
    cx: float,
    cy: float,
    w: float,
    h: float,
    label: str,
    fill: str = "#FEF5E7",
    edge: str = "#B9770E",
    fontsize: float = 8.6,
) -> None:
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    poly = Polygon(pts, closed=True, facecolor=fill, edgecolor=edge, linewidth=1.25, zorder=3)
    ax.add_patch(poly)
    ax.text(
        cx,
        cy,
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=PALETTE["text_dark"],
        linespacing=1.18,
        zorder=4,
    )


def _draw_arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    label: str = "",
    label_offset: tuple[float, float] = (0.0, 0.0),
    rad: float = 0.0,
    ls: str = "-",
    color: str | None = None,
    fontsize: float = 8.0,
    lw: float = 1.25,
) -> None:
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        linestyle=ls,
        linewidth=lw,
        color=color or PALETTE["arrow"],
        zorder=2,
    )
    ax.add_patch(arr)
    if label:
        mx = (start[0] + end[0]) / 2.0 + label_offset[0]
        my = (start[1] + end[1]) / 2.0 + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="semibold",
            color=color or PALETTE["text_dark"],
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
            zorder=5,
        )


def _add_title_and_footer(fig: plt.Figure, title: str, footer: str) -> None:
    fig.suptitle(title, fontsize=12.5, fontweight="bold", color=PALETTE["text_dark"], y=0.97)
    fig.text(0.5, 0.012, footer, ha="center", fontsize=8.2, color=PALETTE["text_muted"])


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)
    return png_path, svg_path


def draw_fig_3_1(out_dir: Path) -> tuple[Path, Path]:
    """Fig 3.1: End-to-End AERO RAG System Architecture."""
    fig, ax = _new_canvas((14.2, 6.6), (0, 16.5), (0, 8.8))

    # Top container: Offline Preparation
    ax.add_patch(
        FancyBboxPatch(
            (0.35, 5.25), 15.8, 2.65,
            boxstyle="round,pad=0.1,rounding_size=0.3",
            facecolor="#F8FAFC", edgecolor="#CBD5E1", linestyle="--", linewidth=1.0, zorder=1,
        )
    )
    ax.text(0.65, 7.62, "Offline / Corpus Preparation Stage (RAGPipeline.__init__)", fontsize=8.8, fontweight="bold", color="#334155")

    # Bottom container: Online Stage (kept clearly separated vertically from top container)
    ax.add_patch(
        FancyBboxPatch(
            (0.35, 0.55), 15.8, 3.75,
            boxstyle="round,pad=0.1,rounding_size=0.3",
            facecolor="#F8FAFC", edgecolor="#CBD5E1", linestyle="--", linewidth=1.0, zorder=1,
        )
    )
    ax.text(0.65, 4.02, "Online Query, Shared-Pool Selection, and Answer Generation Stage", fontsize=8.8, fontweight="bold", color="#334155")

    # Top row boxes
    _draw_box(ax, 0.7, 5.65, 3.0, 1.45, "Documents", "context_paragraphs or *.txt\n(src/document_loader.py)", PALETTE["slate_fill"], PALETTE["slate_edge"])
    _draw_box(ax, 4.45, 5.65, 3.25, 1.45, "Word-Window Chunking", "split_documents()\nchunk_size=80w, overlap=20w", PALETTE["slate_fill"], PALETTE["slate_edge"])
    _draw_box(ax, 8.45, 5.65, 3.55, 1.45, "Chunk Embeddings", "Embedder (all-MiniLM-L6-v2)\nL2-normalized float32", PALETTE["blue_fill"], PALETTE["blue_edge"])
    _draw_box(ax, 12.75, 5.65, 3.05, 1.45, "FAISS VectorStore", "faiss.IndexFlatIP\nStores vectors for reuse", PALETTE["blue_fill"], PALETTE["blue_edge"])

    _draw_arrow(ax, (3.76, 6.38), (4.39, 6.38))
    _draw_arrow(ax, (7.76, 6.38), (8.39, 6.38))
    _draw_arrow(ax, (12.06, 6.38), (12.69, 6.38))

    # Bottom row boxes
    _draw_box(ax, 0.65, 1.75, 2.55, 1.5, "User Query (q)", "Encoded via same\nall-MiniLM-L6-v2 Embedder", PALETTE["slate_fill"], PALETTE["slate_edge"], sub_size=7.4)
    _draw_box(ax, 3.85, 1.75, 2.8, 1.5, "Top-K Retrieval", "VectorStore.search(q, K)\nCosine similarity ranking", PALETTE["blue_fill"], PALETTE["blue_edge"], sub_size=7.4)
    _draw_box(
        ax, 7.35, 0.85, 4.5, 2.95,
        "Shared Candidate Pool C\n& Evidence Selection",
        "Stored vectors: get_embeddings(C)\nBaselines: STANDARD_RAG, BUDGET_MATCHED\nCore AEOS: GREEDY_AEOS, EXACT_AEOS\nResearch: BEAM, SWAP, SENTENCE, COVERAGE",
        PALETTE["teal_fill"], PALETTE["teal_edge"], title_size=9.2, sub_size=7.2,
    )
    _draw_box(ax, 12.7, 2.35, 3.15, 1.4, "Prompt & LLM", "build_context([Source: title])\nOllama Qwen3-4B (temp=0)\nor deterministic extractive", PALETTE["amber_fill"], PALETTE["amber_edge"], sub_size=7.2)
    _draw_box(ax, 12.7, 0.80, 3.15, 1.05, "Final Answer & Metrics", "PipelineResult, EM / F1,\nEvP / R / F1, Pair / ParaRec", PALETTE["purple_fill"], PALETTE["purple_edge"], sub_size=7.3)

    # Arrows
    _draw_arrow(ax, (3.26, 2.50), (3.79, 2.50))
    _draw_arrow(ax, (13.6, 5.60), (5.25, 3.30), label="Index search", label_offset=(0.55, 0.34), rad=0.08)
    _draw_arrow(ax, (6.71, 2.50), (7.29, 2.50), label="C", label_offset=(0.0, 0.25))
    _draw_arrow(ax, (14.4, 5.60), (9.95, 3.86), label="Stored e_i", label_offset=(0.95, 0.05), ls="--", color="#2B5C8F")
    _draw_arrow(ax, (11.91, 3.05), (12.64, 3.05), label="S", label_offset=(0.0, 0.25))
    _draw_arrow(ax, (14.28, 2.30), (14.28, 1.91))

    _add_title_and_footer(
        fig,
        "Figure 3.1: End-to-End AERO Retrieval-Augmented Generation System Architecture",
        "Verified against src/rag_pipeline.py, src/chunking.py, src/embeddings.py, src/vector_store.py, src/aeos.py, src/llm.py",
    )
    return _save_both(fig, out_dir, "fig_3_1_system_architecture")


def draw_fig_3_2(out_dir: Path) -> tuple[Path, Path]:
    """Fig 3.2: AEOS Pipeline Mathematical Workflow."""
    fig, ax = _new_canvas((14.6, 5.4), (0, 18.2), (0, 6.6))

    _draw_box(ax, 0.4, 3.0, 2.1, 1.6, "1. Query Input", "q -> unit vector\nq_unit in R^d", PALETTE["slate_fill"], PALETTE["slate_edge"], sub_size=7.6)
    _draw_box(ax, 3.05, 3.0, 2.5, 1.6, "2. Retrieve Top-K", "FAISS IndexFlatIP\nPool C = {C1..CK}\nwith scores r_i", PALETTE["blue_fill"], PALETTE["blue_edge"], sub_size=7.6)
    _draw_box(ax, 6.1, 2.75, 3.3, 2.1, "3. Relevance, Cost &\nPairwise Similarity", "r_i = cos(q, C_i)\ncost_i = |words(C_i)|\ns_ij = max(0, cos(e_i, e_j))", PALETTE["blue_fill"], PALETTE["blue_edge"], sub_size=7.6)
    _draw_box(ax, 9.95, 2.55, 3.55, 2.5, "4. Budget-Constrained\nSubset Selection", "max U(S) = sum r_i\n  - lambda * sum_{i<j} s_ij\ns.t. sum cost_i <= B\n(lambda=0.25; B=120 or 240)", PALETTE["teal_fill"], PALETTE["teal_edge"], sub_size=7.6)
    _draw_box(ax, 14.05, 3.0, 1.95, 1.6, "5. Selected\nEvidence S", "Feasible subset\nS <= C & logs", PALETTE["purple_fill"], PALETTE["purple_edge"], sub_size=7.5)
    _draw_box(ax, 16.45, 3.0, 1.45, 1.6, "6. Answer", "Prompt +\nLLM (T=0)", PALETTE["amber_fill"], PALETTE["amber_edge"], sub_size=7.5)

    _draw_arrow(ax, (2.56, 3.80), (2.99, 3.80))
    _draw_arrow(ax, (5.61, 3.80), (6.04, 3.80))
    _draw_arrow(ax, (9.46, 3.80), (9.89, 3.80))
    _draw_arrow(ax, (13.56, 3.80), (13.99, 3.80))
    _draw_arrow(ax, (16.06, 3.80), (16.39, 3.80))

    _draw_box(
        ax,
        0.4,
        0.55,
        8.6,
        1.45,
        "Baseline & Experimental Granularity / Objective Comparisons",
        "STANDARD_RAG (all Top-K) | BUDGET_MATCHED (rank truncation <= B)\nSENTENCE_AEOS (paragraph sentences + U(S))\nCOVERAGE_AEOS (U_cov(S) = U(S) + gamma * |G(S)|)",
        "#FFFFFF",
        PALETTE["slate_edge"],
        title_size=8.6,
        sub_size=7.3,
        lw=1.0,
    )

    _draw_box(
        ax,
        9.55,
        0.55,
        5.0,
        1.45,
        "Optimizers Over Fixed U(S) & Budget B",
        "GREEDY_AEOS (production) | EXACT_AEOS (2^K ref)\nBEAM_AEOS (W=4) | SWAP_AEOS (1-for-1)",
        "#FFFFFF",
        PALETTE["teal_edge"],
        title_size=8.6,
        sub_size=7.3,
        lw=1.0,
    )
    _draw_arrow(ax, (11.73, 2.06), (11.73, 2.50), ls="--", color=PALETTE["teal_edge"])

    _add_title_and_footer(
        fig,
        "Figure 3.2: AEOS Pipeline and Mathematical Optimization Workflow",
        "Notation follows docs/aeos_formulation.md; fixed redundancy weight lambda = 0.25 and word budget B (default 120; 240 in HotpotQA runs)",
    )
    return _save_both(fig, out_dir, "fig_3_2_aeos_pipeline")


def draw_fig_3_3(out_dir: Path) -> tuple[Path, Path]:
    """Fig 3.3: Flowchart of Implemented Greedy Marginal-Utility Selection Algorithm (select_chunks)."""
    fig, ax = _new_canvas((11.6, 10.0), (0, 15), (0, 14.0))

    # Wider boxes with generous padding
    _draw_box(
        ax, 2.35, 12.1, 6.7, 1.35,
        "Start & Input Validation (select_chunks)",
        "Normalize embeddings: e_i <- e_i / ||e_i||_2 (raise on zero vectors)\nCompute word costs cost_i; validate max_words > 0, lambda >= 0",
        PALETTE["slate_fill"], PALETTE["slate_edge"], title_size=9.2, sub_size=7.5,
    )
    _draw_box(
        ax, 2.7, 10.45, 6.0, 1.05,
        "Initialize Selection State",
        "S <- empty list, words_used <- 0, remaining <- [0, ..., K-1]",
        PALETTE["blue_fill"], PALETTE["blue_edge"], title_size=9.2, sub_size=7.6,
    )
    _draw_arrow(ax, (5.7, 12.04), (5.7, 11.56))

    _draw_diamond(ax, 5.7, 9.15, 4.3, 1.25, "remaining\nnon-empty?", PALETTE["amber_fill"], PALETTE["amber_edge"], fontsize=8.8)
    _draw_arrow(ax, (5.7, 10.39), (5.7, 9.83))

    # Return box positioned far right cleanly
    _draw_box(
        ax, 11.15, 4.85, 3.45, 1.75,
        "Return SelectionResult",
        "selected_chunks = S\ndiagnostics (per chunk)\ntotal_words_before / after",
        PALETTE["purple_fill"], PALETTE["purple_edge"], title_size=8.9, sub_size=7.4,
    )
    _draw_arrow(ax, (7.90, 9.15), (12.88, 9.15), label="No", label_offset=(-1.4, 0.25))
    _draw_arrow(ax, (12.88, 9.15), (12.88, 6.66))

    _draw_box(
        ax, 2.55, 6.9, 6.3, 1.25,
        "Scan remaining Candidates i in Retrieval Order",
        "redundancy_i = sum_{j in S} max(0, dot(e_i, e_j))\nDelta_U(i | S) = r_i - lambda * redundancy_i",
        PALETTE["blue_fill"], PALETTE["blue_edge"], title_size=8.9, sub_size=7.5,
    )
    _draw_arrow(ax, (5.7, 8.48), (5.7, 8.21), label="Yes", label_offset=(0.35, 0.02))

    _draw_diamond(ax, 5.7, 5.45, 4.4, 1.3, "words_used + cost_i\n<= B ?", PALETTE["amber_fill"], PALETTE["amber_edge"], fontsize=8.5)
    _draw_arrow(ax, (5.7, 6.84), (5.7, 6.16))

    _draw_box(
        ax, 0.25, 4.88, 2.55, 1.15,
        "Reject (Budget)",
        "reason =\n'rejected_word_budget'",
        PALETTE["coral_fill"], PALETTE["coral_edge"], title_size=8.4, sub_size=7.2,
    )
    _draw_arrow(ax, (3.45, 5.45), (2.86, 5.45), label="No", label_offset=(0.0, 0.24))

    _draw_diamond(ax, 5.7, 3.65, 4.4, 1.3, "Marginal Gain\nDelta_U(i | S) > 0 ?", PALETTE["amber_fill"], PALETTE["amber_edge"], fontsize=8.5)
    _draw_arrow(ax, (5.7, 4.75), (5.7, 4.35), label="Yes", label_offset=(0.35, 0.02))

    _draw_box(
        ax, 0.25, 3.08, 2.55, 1.15,
        "Reject (Utility <= 0)",
        "reason = 'rejected_\nnon_positive_utility'",
        PALETTE["coral_fill"], PALETTE["coral_edge"], title_size=8.2, sub_size=7.1,
    )
    _draw_arrow(ax, (3.45, 3.65), (2.86, 3.65), label="No", label_offset=(0.0, 0.24))

    _draw_box(
        ax, 2.5, 1.72, 6.4, 1.05,
        "Keep in next_remaining & Track Best",
        "Update best if Delta_U > best_util + 1e-9 (retrieval-order tie-break)",
        PALETTE["slate_fill"], PALETTE["slate_edge"], title_size=8.6, sub_size=7.3,
    )
    _draw_arrow(ax, (5.7, 2.95), (5.7, 2.83), label="Yes", label_offset=(0.35, 0.06))

    _draw_diamond(ax, 5.7, 0.68, 3.9, 1.02, "best_index\nfound?", PALETTE["amber_fill"], PALETTE["amber_edge"], fontsize=8.5)
    _draw_arrow(ax, (5.7, 1.66), (5.7, 1.24))

    # Stop path -> Return
    _draw_arrow(ax, (7.70, 0.68), (12.88, 0.68), label="No (Stop)", label_offset=(-0.4, 0.24))
    _draw_arrow(ax, (12.88, 0.68), (12.88, 4.80))

    # Select Best Chunk box positioned cleanly in open middle-right gap
    _draw_box(
        ax, 8.95, 2.9, 2.0, 1.75,
        "Select Best\nChunk",
        "S.append(best)\nwords_used += cost\nreason='selected'\nupdate remaining",
        PALETTE["teal_fill"], PALETTE["teal_edge"], title_size=8.3, sub_size=7.0,
    )
    _draw_arrow(ax, (7.55, 0.96), (9.95, 2.84), label="Yes", label_offset=(0.45, -0.15), rad=0.14)
    _draw_arrow(ax, (9.95, 4.71), (7.85, 8.92), label="Next\niteration", label_offset=(0.82, 0.15), rad=-0.16)

    _add_title_and_footer(
        fig,
        "Figure 3.3: Greedy AEOS Iterative Marginal-Utility Algorithm Flowchart",
        "Exact implementation in src/aeos.py (select_chunks); worst-case complexity O(K^2) with deterministic retrieval-order tie-breaking",
    )
    return _save_both(fig, out_dir, "fig_3_3_greedy_aeos")


def draw_fig_3_4(out_dir: Path) -> tuple[Path, Path]:
    """Fig 3.4: Conceptual Comparison of Greedy, Exact, Beam, and Swap Optimizers."""
    fig, ax = _new_canvas((15.0, 7.6), (0, 16.4), (0, 9.2))

    _draw_box(
        ax,
        0.45,
        7.35,
        15.5,
        1.1,
        "Shared Problem Over Identical Top-K Candidate Pool C",
        "Maximize  U(S) = sum_{i in S} r_i  -  lambda * sum_{i<j, i,j in S} max(0, cos(e_i, e_j))      subject to  sum_{i in S} cost_i <= B,   x_i in {0, 1}",
        PALETTE["slate_fill"],
        PALETTE["slate_edge"],
        title_size=10.0,
        sub_size=8.4,
    )

    cols = [
        {
            "x": 0.45,
            "title": "1. Greedy AEOS",
            "src": "src/aeos.py\n(select_chunks)",
            "fill": PALETTE["blue_fill"],
            "edge": PALETTE["blue_edge"],
            "proc": "Single-Path Constructive\nStart from S = empty\nAdd argmax Delta_U(i|S) > 0\nNever backtracks",
            "tie": "Tie-break: Retrieval order (1e-9)\nComplexity: O(K^2)",
            "prop": "Fast production baseline;\nExact rate (N=150, K=5): 88.7%\nDrops to 58.0% at K=10 (N=50)",
        },
        {
            "x": 4.40,
            "title": "2. Exact AEOS",
            "src": "src/exact_optimizer.py\n(optimize_exact)",
            "fill": PALETTE["purple_fill"],
            "edge": PALETTE["purple_edge"],
            "proc": "Exhaustive Bitmask Search\nEnumerate all 2^K - 1 masks\nDiscard sum(cost) > B\nEvaluate full U(S)",
            "tie": "Tie-break: Min bitmask (1e-9)\nComplexity: O(2^K * K^2)",
            "prop": "Guaranteed global optimum;\nResearch oracle reference;\nExponential cost as K grows",
        },
        {
            "x": 8.35,
            "title": "3. Beam AEOS",
            "src": "src/search_optimizers.py\n(beam_search_aeos)",
            "fill": PALETTE["amber_fill"],
            "edge": PALETTE["amber_edge"],
            "proc": "Breadth-First Beam Search\nKeep top-W feasible states/depth\nExpand Delta_U > 1e-9 (W=4)\nTrack best feasible mask",
            "tie": "Tie-break: (-U(S), mask) (1e-9)\nComplexity: O(W * K^3)",
            "prop": "Polynomial alternative;\n150/150 Exact match at K=5;\n88% exact at K=10 in 0.37ms",
        },
        {
            "x": 12.30,
            "title": "4. Swap AEOS",
            "src": "src/search_optimizers.py\n(swap_search_aeos)",
            "fill": PALETTE["teal_fill"],
            "edge": PALETTE["teal_edge"],
            "proc": "Greedy + Local Refinement\nInitialize S from Greedy AEOS\nEvaluate all feasible 1-for-1\nswaps (out in S, in not in S)",
            "tie": "Tie-break: Min new mask (1e-9)\nStop when max Delta_U <= 1e-9",
            "prop": "Fixed cardinality |S| after init;\n146/150 Exact match at K=5;\n82% exact at K=10 in 0.39ms",
        },
    ]

    for col in cols:
        cx = col["x"]
        cw = 3.65
        ax.add_patch(
            FancyBboxPatch(
                (cx, 0.55), cw, 6.3,
                boxstyle="round,pad=0.06,rounding_size=0.28",
                facecolor="#FFFFFF", edgecolor=col["edge"], linewidth=1.4, zorder=2,
            )
        )
        _draw_box(ax, cx + 0.14, 5.65, cw - 0.28, 1.05, col["title"], col["src"], col["fill"], col["edge"], title_size=9.3, sub_size=7.2, zorder=3)
        _draw_box(ax, cx + 0.14, 3.72, cw - 0.28, 1.60, "Search Procedure", col["proc"], "#F8FAFC", "#94A3B8", title_size=8.4, sub_size=7.3, lw=0.9, zorder=3)
        _draw_box(ax, cx + 0.14, 2.28, cw - 0.28, 1.12, "Determinism & Scaling", col["tie"], "#F8FAFC", "#94A3B8", title_size=8.4, sub_size=7.2, lw=0.9, zorder=3)
        _draw_box(ax, cx + 0.14, 0.72, cw - 0.28, 1.25, "Empirical Trade-Off", col["prop"], col["fill"], col["edge"], title_size=8.4, sub_size=7.2, lw=0.9, zorder=3)

        mid_x = cx + cw / 2.0
        _draw_arrow(ax, (mid_x, 5.59), (mid_x, 5.38), color=col["edge"], lw=1.0)
        _draw_arrow(ax, (mid_x, 3.66), (mid_x, 3.46), color=col["edge"], lw=1.0)
        _draw_arrow(ax, (mid_x, 2.22), (mid_x, 2.03), color=col["edge"], lw=1.0)
        _draw_arrow(ax, (mid_x, 7.30), (mid_x, 6.92), lw=1.15)

    _add_title_and_footer(
        fig,
        "Figure 3.4: Conceptual Comparison of Optimizers Over the Fixed AEOS Objective",
        "All four strategies operate over identical retrieved candidate pools and enforce the same pairwise objective U(S) and word budget B",
    )
    return _save_both(fig, out_dir, "fig_3_4_optimizer_comparison")


def draw_fig_3_5(out_dir: Path) -> tuple[Path, Path]:
    """Fig 3.5: Three-Way Research Gap Taxonomy Mapped Onto the AERO Pipeline."""
    fig, ax = _new_canvas((15.0, 7.6), (0, 16.4), (0, 9.1))

    _draw_box(ax, 0.45, 6.3, 2.75, 1.4, "1. Documents &\nChunking", "80w / 20w overlap\n(Fixed window)", PALETTE["slate_fill"], PALETTE["slate_edge"], title_size=9.0, sub_size=7.5)
    _draw_box(ax, 3.75, 6.3, 3.0, 1.4, "2. Dense Retrieval", "all-MiniLM-L6-v2\nFAISS Top-K pool C", PALETTE["coral_fill"], PALETTE["coral_edge"], title_size=9.0, sub_size=7.5)
    _draw_box(ax, 7.35, 6.3, 3.55, 1.4, "3. Subset Selection\n(Optimizer + Objective)", "Maximize U(S) (or U_cov)\nunder budget B", PALETTE["amber_fill"], PALETTE["amber_edge"], title_size=9.0, sub_size=7.5)
    _draw_box(ax, 11.55, 6.3, 4.4, 1.4, "4. LLM Generation &\nPost-Hoc Evaluation", "Qwen3-4B (temp=0)\nEM, F1, EvP/R/F1, Pair/ParaRec", PALETTE["teal_fill"], PALETTE["teal_edge"], title_size=9.0, sub_size=7.5)

    _draw_arrow(ax, (3.26, 7.00), (3.69, 7.00))
    _draw_arrow(ax, (6.81, 7.00), (7.29, 7.00), label="C", label_offset=(0.0, 0.26))
    _draw_arrow(ax, (10.96, 7.00), (11.49, 7.00), label="S", label_offset=(0.0, 0.26))

    gaps = [
        {
            "x": 0.45,
            "w": 4.85,
            "anchor": (5.25, 6.24),
            "fill": PALETTE["coral_fill"],
            "edge": PALETTE["coral_edge"],
            "title": "A. RETRIEVAL GAP",
            "where": "Origin: Chunking + Single-Hop Top-K Retrieval",
            "defn": "Gold supporting facts are missing from Top-K\nFAISS pool C before selection runs.\nPost-retrieval selectors cannot recover missed hops.",
            "test": "Empirical Test & Ceiling:\n• Compare unconstrained Top-5 STANDARD_RAG\n  (PairRec = 0.587 overall; 0.525 bridge, N=150)\n• Reveals 41.3% pre-selection joint-pair ceiling.",
        },
        {
            "x": 5.78,
            "w": 4.85,
            "anchor": (8.70, 6.24),
            "fill": PALETTE["amber_fill"],
            "edge": PALETTE["amber_edge"],
            "title": "B. SEARCH GAP",
            "where": "Origin: Heuristic Approximation of Fixed U(S)",
            "defn": "Utility shortfall from failing to find the global\noptimum over fixed pool C and fixed objective U(S):\n  Search Gap(alg) = U(S_exact) - U(S_alg)",
            "test": "Empirical Test (Steps 2 & 4):\n• GREEDY vs SWAP vs BEAM (W=4) vs EXACT\n• BEAM closes Search Gap (150/150 exact at K=5)\n  yet gives negligible QA delta (+0.007 EM, p=1.0).",
        },
        {
            "x": 11.10,
            "w": 4.85,
            "anchor": (9.75, 6.24),
            "fill": PALETTE["blue_fill"],
            "edge": PALETTE["blue_edge"],
            "title": "C. OBJECTIVE & GRANULARITY GAP",
            "where": "Origin: Proxy Utility U(S) & 80w Chunk Cuts",
            "defn": "Mismatch between cosine relevance/redundancy U(S)\n(or chunk truncation) and multi-hop support\ncompleteness (PairRec) & LLM QA accuracy.",
            "test": "Empirical Test (Steps 3 & 4):\n• Lambda sweep (0..0.5) & COVERAGE_AEOS\n• SENTENCE_AEOS isolates granularity (+0.081 EvF1,\n  p_holm=7.9e-9, but -0.147 PairRec, 0.300 EM).",
        },
    ]

    for g in gaps:
        gx, gw = g["x"], g["w"]
        ax.add_patch(
            FancyBboxPatch(
                (gx, 0.55), gw, 4.95,
                boxstyle="round,pad=0.06,rounding_size=0.28",
                facecolor="#FFFFFF", edgecolor=g["edge"], linewidth=1.45, zorder=2,
            )
        )
        _draw_box(ax, gx + 0.14, 4.48, gw - 0.28, 0.88, g["title"], g["where"], g["fill"], g["edge"], title_size=9.4, sub_size=7.4)
        _draw_box(ax, gx + 0.14, 2.65, gw - 0.28, 1.60, "Operational Definition", g["defn"], "#F8FAFC", "#94A3B8", title_size=8.4, sub_size=7.3, lw=0.9)
        _draw_box(ax, gx + 0.14, 0.72, gw - 0.28, 1.72, "What AERO Experiments Test", g["test"], g["fill"], g["edge"], title_size=8.4, sub_size=7.15, lw=0.9)

        top_center = (gx + gw / 2.0, 5.56)
        _draw_arrow(ax, g["anchor"], top_center, color=g["edge"], ls="--", lw=1.35)

    _add_title_and_footer(
        fig,
        "Figure 3.5: Three-Way Research Gap Taxonomy Across the AERO Evaluation Pipeline",
        "Sources: docs/IMPLEMENTATION_PLAN.md, docs/aeos_formulation.md, docs/FINAL_RESEARCH_AUDIT.md; gold supporting_facts are post-hoc only",
    )
    return _save_both(fig, out_dir, "fig_3_5_research_gap_taxonomy")


def generate_all_methodology_diagrams(out_dir: Path = DEFAULT_OUT_DIR) -> list[tuple[Path, Path]]:
    _configure_style()
    return [
        draw_fig_3_1(out_dir),
        draw_fig_3_2(out_dir),
        draw_fig_3_3(out_dir),
        draw_fig_3_4(out_dir),
        draw_fig_3_5(out_dir),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Chapter 3 methodology diagrams (300 DPI PNG + SVG).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    outputs = generate_all_methodology_diagrams(args.out_dir)
    for png_path, svg_path in outputs:
        print(f"Generated: {png_path} | {svg_path}")


if __name__ == "__main__":
    main()
