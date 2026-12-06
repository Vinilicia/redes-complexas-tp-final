import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

OUTPUT_DIR = Path("./plots")

GEXF_FILES = [
    "community1_all_network_A.gexf",
    "community1_all_network_B.gexf",
    "community1_all_network_C.gexf",
    "community2_no_urls_network_A.gexf",
    "community2_no_urls_network_C.gexf",
    "community3_reliable_urls_network_A.gexf",
    "community3_reliable_urls_network_C.gexf",
    "community4_unreliable_urls_network_A.gexf",
    "community4_unreliable_urls_network_C.gexf",
]


def clean_label(text: str) -> str:
    """Standardize labels for plots, replacing 'reliable' with 'relevant'."""
    return (
        str(text)
        .replace("reliable_urls", "relevant_urls")
        .replace("Reliable", "Relevant")
        .replace("reliable", "relevant")
        .replace("_network_", " | ")
        .replace(".gexf", "")
    )


def plot_scale_overview(df_comp: pd.DataFrame):
    labels = [clean_label(f) for f in df_comp["file"]]
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.bar(x - width / 2, df_comp["nodes"], width=width, label="Nodes")
    ax.bar(x + width / 2, df_comp["edges"], width=width, label="Edges")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Count (log scale)")
    ax.set_title("Network Scale: Nodes and Edges Across Communities")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_network_scale_overview.png", dpi=200)
    plt.close()


def plot_assortativity(df_comp: pd.DataFrame):
    df_sub = df_comp.dropna(subset=["degree_assortativity"]).copy()
    labels = [clean_label(f) for f in df_sub["file"]]
    vals = df_sub["degree_assortativity"].tolist()

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    y = np.arange(len(labels))
    ax.barh(y, vals)
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlabel("Degree Assortativity Coefficient")
    ax.set_title("Degree Assortativity Across Networks")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    min_val = min(vals)
    max_val = max(0.0, max(vals))
    ax.set_xlim(min_val - 0.055, max_val + 0.02)

    for idx, v in enumerate(vals):
        offset = 0.006 if v >= 0 else -0.006
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, idx, f"{v:.4f}", va="center", ha=ha, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_degree_assortativity.png", dpi=200)
    plt.close()


def plot_robustness_auc(df_comp: pd.DataFrame):
    labels = [clean_label(f) for f in df_comp["file"]]
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.bar(x - width / 2, df_comp["robustness_auc_targeted"], width=width, label="Targeted Attack (Top Degree)")
    ax.bar(x + width / 2, df_comp["robustness_auc_random"], width=width, label="Random Failure")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Mean Remaining LCC Fraction (AUC)")
    ax.set_title("Structural Robustness: Targeted Attack vs. Random Failure")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_robustness_auc_comparison.png", dpi=200)
    plt.close()


def plot_robustness_curves(df_curves: pd.DataFrame):
    files = df_curves["file"].unique().tolist()
    if not files:
        return

    cols = 3
    rows = math.ceil(len(files) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4.6 * rows), sharex=True, sharey=True)
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, fname in zip(axes, files):
        sub = df_curves[df_curves["file"] == fname].sort_values("fraction_removed")
        ax.plot(sub["fraction_removed"], sub["lcc_targeted_attack"], marker="o", markersize=4.5, linewidth=1.8, label="Targeted")
        ax.plot(sub["fraction_removed"], sub["lcc_random_failure"], marker="s", markersize=4.5, linewidth=1.8, label="Random")
        ax.set_title(clean_label(fname), fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Fraction of Nodes Removed", fontsize=9.5)
        ax.set_ylabel("Remaining LCC Fraction", fontsize=9.5)
        ax.tick_params(labelsize=9)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(fontsize=9, loc="upper right")

    for ax in axes[len(files):]:
        ax.set_visible(False)

    plt.suptitle("LCC Degradation Curves Under Node Removal", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_robustness_curves_by_network.png", dpi=200, bbox_inches="tight")
    plt.close()


def plot_clustering_and_modularity(df_compl: pd.DataFrame):
    labels = [clean_label(f) for f in df_compl["file"]]
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.bar(x - width / 2, df_compl["avg_clustering"], width=width, label="Avg Clustering Coefficient")
    ax.bar(x + width / 2, df_compl["louvain_modularity"].fillna(0), width=width, label="Louvain Modularity")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Metric Value")
    ax.set_title("Local Cohesion (Clustering) and Community Structure (Modularity)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "05_clustering_and_modularity.png", dpi=200)
    plt.close()


def plot_c3_vs_c4_comparison(df_comp: pd.DataFrame, df_compl: pd.DataFrame):
    merged = pd.merge(df_comp, df_compl, on=["file", "nodes", "edges"], how="inner")
    c3 = merged[merged["file"].str.contains("community3_reliable_urls")].copy()
    c4 = merged[merged["file"].str.contains("community4_unreliable_urls")].copy()

    if c3.empty or c4.empty:
        return

    c3["net_type"] = c3["file"].apply(lambda s: "Network A (Forwarding)" if "_network_A" in s else "Network C (Replies)")
    c4["net_type"] = c4["file"].apply(lambda s: "Network A (Forwarding)" if "_network_A" in s else "Network C (Replies)")

    comp_df = pd.merge(c3, c4, on="net_type", suffixes=("_relevant", "_unreliable"))
    net_labels = comp_df["net_type"].tolist()
    x = np.arange(len(net_labels))
    width = 0.34

    metrics = [
        ("nodes_relevant", "nodes_unreliable", "Nodes (log scale)", "Node Count", True),
        ("edges_relevant", "edges_unreliable", "Edges (log scale)", "Edge Count", True),
        ("avg_degree_relevant", "avg_degree_unreliable", "Average Degree", "Mean Degree", False),
        ("avg_clustering_relevant", "avg_clustering_unreliable", "Average Clustering", "Clustering Coefficient", False),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    axes = axes.flatten()

    for ax, (col_rel, col_unrel, title, ylabel, is_log) in zip(axes, metrics):
        vals_rel = comp_df[col_rel].tolist()
        vals_unrel = comp_df[col_unrel].tolist()
        ax.bar(x - width / 2, vals_rel, width=width, label="Relevant URLs (C3)")
        ax.bar(x + width / 2, vals_unrel, width=width, label="Unreliable URLs (C4)")

        max_v = max(vals_rel + vals_unrel)
        if is_log:
            ax.set_yscale("log")
            ax.set_ylim(100, max_v * 2.5)
        else:
            ax.set_ylim(0, max_v * 1.28)

        ax.set_xticks(x)
        ax.set_xticklabels(net_labels, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5, loc="upper left")

    plt.suptitle("Relevant URLs (C3) vs. Unreliable URLs (C4): Structural Comparison", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "06_c3_vs_c4_structural_comparison.png", dpi=200)
    plt.close()


def plot_c3_c4_overlap(graphs: dict):
    f3_a, f4_a = "community3_reliable_urls_network_A.gexf", "community4_unreliable_urls_network_A.gexf"
    f3_c, f4_c = "community3_reliable_urls_network_C.gexf", "community4_unreliable_urls_network_C.gexf"

    pairs = []
    for label, fa, fb in [("Network A (Forwarding)", f3_a, f4_a), ("Network C (Replies)", f3_c, f4_c)]:
        if fa in graphs and fb in graphs:
            s3 = set(graphs[fa].nodes())
            s4 = set(graphs[fb].nodes())
            shared = len(s3 & s4)
            only_rel = len(s3 - s4)
            only_unrel = len(s4 - s3)
            union = len(s3 | s4)
            jaccard = shared / union if union else 0.0
            pairs.append((label, only_rel, shared, only_unrel, jaccard))

    if not pairs:
        return

    labels = [p[0] for p in pairs]
    only_rel_vals = [p[1] for p in pairs]
    shared_vals = [p[2] for p in pairs]
    only_unrel_vals = [p[3] for p in pairs]
    jaccards = [p[4] for p in pairs]

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].bar(x, only_rel_vals, label="Only Relevant (C3)")
    axes[0].bar(x, shared_vals, bottom=only_rel_vals, label="Shared (C3 ∩ C4)")
    bottom2 = np.array(only_rel_vals) + np.array(shared_vals)
    axes[0].bar(x, only_unrel_vals, bottom=bottom2, label="Only Unreliable (C4)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Number of Nodes")
    axes[0].set_title("Node Partition Between C3 and C4")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5)

    axes[1].bar(x, jaccards, width=0.45)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, max(jaccards + [0.2]) * 1.25)
    axes[1].set_ylabel("Jaccard Similarity")
    axes[1].set_title("Node Overlap (Jaccard Index)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for idx, j in enumerate(jaccards):
        axes[1].text(idx, j + 0.005, f"{j:.4f}", ha="center", va="bottom", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "07_c3_c4_node_overlap.png", dpi=200)
    plt.close()


def plot_top_domains(clf_path=Path("./domain_classification.json")):
    if not clf_path.exists():
        return
    with open(clf_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rel_items = sorted(
        data.get("reliable_domains", {}).items(),
        key=lambda kv: kv[1].get("tg_mentions", 0),
        reverse=True,
    )[:12]
    unrel_items = sorted(
        data.get("unreliable_domains", {}).items(),
        key=lambda kv: kv[1].get("tg_mentions", 0),
        reverse=True,
    )[:12]

    if not rel_items and not unrel_items:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    if rel_items:
        doms_r = [k for k, _ in rel_items][::-1]
        vals_r = [v.get("tg_mentions", 0) for _, v in rel_items][::-1]
        axes[0].barh(doms_r, vals_r)
        axes[0].set_title("Top Domains in Relevant URLs Group (Telegram Mentions)")
        axes[0].set_xlabel("Telegram Mentions")
        axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    if unrel_items:
        doms_u = [k for k, _ in unrel_items][::-1]
        vals_u = [v.get("tg_mentions", 0) for _, v in unrel_items][::-1]
        axes[1].barh(doms_u, vals_u)
        axes[1].set_title("Top Domains in Unreliable URLs Group (Telegram Mentions)")
        axes[1].set_xlabel("Telegram Mentions")
        axes[1].grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "08_top_domains_c3_vs_c4.png", dpi=200)
    plt.close()


def plot_degree_distributions(graphs: dict):
    valid = [(name, g) for name, g in graphs.items() if g.number_of_nodes() > 0]
    if not valid:
        return

    cols = 3
    rows = math.ceil(len(valid) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4.6 * rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, (name, graph) in zip(axes, valid):
        degs = [d for _, d in graph.degree() if d > 0]
        if not degs:
            ax.set_title(f"{clean_label(name)}\n(no edges)", fontsize=10)
            continue
        counts = pd.Series(degs).value_counts().sort_index()
        ax.scatter(counts.index, counts.values, s=22, alpha=0.85)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(clean_label(name), fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Degree (k)", fontsize=9.5)
        ax.set_ylabel("Frequency", fontsize=9.5)
        ax.tick_params(labelsize=9)
        ax.grid(True, linestyle="--", alpha=0.3)

    for ax in axes[len(valid):]:
        ax.set_visible(False)

    plt.suptitle("Log-Log Degree Distributions Across Networks", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "09_degree_distributions_loglog.png", dpi=200, bbox_inches="tight")
    plt.close()


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    comp_path = Path("network_metrics_comparison.csv")
    curves_path = Path("network_robustness_curves.csv")
    compl_path = Path("complementary_metrics.csv")

    graphs = {}
    for fname in GEXF_FILES:
        p = Path(fname)
        if p.exists():
            graphs[fname] = nx.read_gexf(p)

    if comp_path.exists():
        df_comp = pd.read_csv(comp_path)
        plot_scale_overview(df_comp)
        plot_assortativity(df_comp)
        plot_robustness_auc(df_comp)
    else:
        df_comp = None
        print("[Warning] network_metrics_comparison.csv not found.")

    if curves_path.exists():
        df_curves = pd.read_csv(curves_path)
        plot_robustness_curves(df_curves)
    else:
        print("[Warning] network_robustness_curves.csv not found.")

    if compl_path.exists():
        df_compl = pd.read_csv(compl_path)
        plot_clustering_and_modularity(df_compl)
    else:
        df_compl = None
        print("[Warning] complementary_metrics.csv not found.")

    if df_comp is not None and df_compl is not None:
        plot_c3_vs_c4_comparison(df_comp, df_compl)

    if graphs:
        plot_c3_c4_overlap(graphs)
        plot_degree_distributions(graphs)

    plot_top_domains()
    print(f"All available plots saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
