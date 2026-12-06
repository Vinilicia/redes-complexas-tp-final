import math
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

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


def compute_modularity(graph):
    """Compute Louvain modularity on an undirected representation of the graph."""
    if graph.number_of_nodes() < 2 or graph.number_of_edges() == 0:
        return None
    undirected = graph.to_undirected() if graph.is_directed() else graph
    try:
        communities = nx.community.louvain_communities(undirected, weight="weight", seed=42)
        return round(nx.community.modularity(undirected, communities, weight="weight"), 4)
    except Exception:
        return None


def compute_avg_clustering(graph):
    """Compute average clustering coefficient on an undirected graph."""
    if graph.number_of_nodes() < 2 or graph.number_of_edges() == 0:
        return 0.0
    undirected = graph.to_undirected() if graph.is_directed() else graph
    # For very large graphs, average clustering over a sample keeps runtime fast
    nodes = list(undirected.nodes())
    if len(nodes) > 15000:
        import random
        rng = random.Random(42)
        sample_nodes = rng.sample(nodes, 3000)
        vals = nx.clustering(undirected, nodes=sample_nodes)
        return round(sum(vals.values()) / len(vals), 4)
    return round(nx.average_clustering(undirected), 4)


def plot_degree_distributions(graphs_dict, output_path="degree_distributions.png"):
    """Plot log-log degree distributions for the analyzed networks."""
    valid_items = [(name, g) for name, g in graphs_dict.items() if g.number_of_nodes() > 0]
    if not valid_items:
        return

    cols = 3
    rows = math.ceil(len(valid_items) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, (name, graph) in zip(axes, valid_items):
        degrees = [d for _, d in graph.degree() if d > 0]
        if not degrees:
            ax.set_title(f"{name}\n(no non-zero degrees)", fontsize=8)
            continue
        series = pd.Series(degrees).value_counts().sort_index()
        ax.scatter(series.index, series.values, s=14, alpha=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(name.replace("_network_", " | ").replace(".gexf", ""), fontsize=8)
        ax.set_xlabel("Degree (k)", fontsize=8)
        ax.set_ylabel("Count", fontsize=8)
        ax.tick_params(labelsize=7)

    for ax in axes[len(valid_items):]:
        ax.set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved: {output_path}")


def print_c3_c4_overlap(graphs_dict):
    """Print node overlap between Community 3 (reliable) and Community 4 (unreliable)."""
    print("\n=== NODE OVERLAP: COMMUNITY 3 (RELIABLE) VS. COMMUNITY 4 (UNRELIABLE) ===")
    for suffix, label in [("_network_A.gexf", "Network A (Forwarding)"), ("_network_C.gexf", "Network C (Replies)")]:
        f3 = f"community3_reliable_urls{suffix}"
        f4 = f"community4_unreliable_urls{suffix}"
        if f3 in graphs_dict and f4 in graphs_dict:
            n3 = set(graphs_dict[f3].nodes())
            n4 = set(graphs_dict[f4].nodes())
            inter = n3 & n4
            union = n3 | n4
            jaccard = len(inter) / len(union) if union else 0.0
            print(
                f"  {label}: C3={len(n3):,} | C4={len(n4):,} | "
                f"Shared={len(inter):,} | Jaccard={jaccard:.4f}"
            )


def main():
    graphs = {}
    rows = []

    for filename in GEXF_FILES:
        path = Path(filename)
        if not path.exists():
            print(f"[Warning] File not found: {filename}")
            continue
        print(f"Processing {filename}...")
        graph = nx.read_gexf(path)
        graphs[filename] = graph

        degrees = [d for _, d in graph.degree()]
        avg_deg = round(sum(degrees) / len(degrees), 4) if degrees else 0.0
        max_deg = max(degrees) if degrees else 0
        avg_clust = compute_avg_clustering(graph)
        modularity = compute_modularity(graph)

        rows.append({
            "file": filename,
            "nodes": graph.number_of_nodes(),
            "edges": graph.number_of_edges(),
            "avg_degree": avg_deg,
            "max_degree": max_deg,
            "avg_clustering": avg_clust,
            "louvain_modularity": modularity,
        })

    df = pd.DataFrame(rows)
    print("\n=== COMPLEMENTARY METRICS (CLUSTERING, MODULARITY, DEGREE STATS) ===")
    print(df.to_string(index=False))
    df.to_csv("complementary_metrics.csv", index=False)
    print("\nSaved: complementary_metrics.csv")

    plot_degree_distributions(graphs, "degree_distributions.png")
    print_c3_c4_overlap(graphs)


if __name__ == "__main__":
    main()
