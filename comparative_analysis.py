import random
from pathlib import Path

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


def _lcc_fraction(graph, total_nodes):
    """Return the fraction of the largest connected component relative to the original graph."""
    if total_nodes == 0 or graph.number_of_nodes() == 0:
        return 0.0
    if graph.is_directed():
        lcc = max(nx.weakly_connected_components(graph), key=len)
    else:
        lcc = max(nx.connected_components(graph), key=len)
    return len(lcc) / total_nodes


def robustness_curves(graph, steps=10, random_trials=5, seed=42):
    """
    Compute robustness curves (largest component fraction remaining):
    - Targeted attack: iteratively removes the highest-degree node.
    - Random failure: averages multiple random node removal simulations.
    Returns (targeted_curve, random_curve, targeted_auc, random_auc).
    """
    total_nodes = graph.number_of_nodes()
    if total_nodes == 0:
        return [], [], 0.0, 0.0

    # 1. Targeted attack (highest degree)
    targeted_graph = graph.copy()
    targeted_curve = [(0.0, 1.0)]
    for step in range(1, steps + 1):
        frac_removed = step / steps
        target_remaining = max(0, int(round(total_nodes * (1 - frac_removed))))
        while targeted_graph.number_of_nodes() > target_remaining and targeted_graph.number_of_nodes() > 0:
            top_node = max(targeted_graph.degree(), key=lambda item: item[1])[0]
            targeted_graph.remove_node(top_node)
        targeted_curve.append((round(frac_removed, 2), round(_lcc_fraction(targeted_graph, total_nodes), 4)))

    # 2. Random failures
    rng = random.Random(seed)
    all_nodes = list(graph.nodes())
    random_matrix = []

    for _ in range(random_trials):
        shuffled_nodes = all_nodes.copy()
        rng.shuffle(shuffled_nodes)
        random_graph = graph.copy()
        idx = 0
        trial_values = [1.0]
        for step in range(1, steps + 1):
            frac_removed = step / steps
            target_remaining = max(0, int(round(total_nodes * (1 - frac_removed))))
            while random_graph.number_of_nodes() > target_remaining and idx < len(shuffled_nodes):
                random_graph.remove_node(shuffled_nodes[idx])
                idx += 1
            trial_values.append(_lcc_fraction(random_graph, total_nodes))
        random_matrix.append(trial_values)

    random_curve = []
    for i, step in enumerate(range(0, steps + 1)):
        frac = round(step / steps, 2)
        mean_val = sum(trial[i] for trial in random_matrix) / len(random_matrix)
        random_curve.append((frac, round(mean_val, 4)))

    targeted_auc = round(sum(val for _, val in targeted_curve[1:]) / steps, 4)
    random_auc = round(sum(val for _, val in random_curve[1:]) / steps, 4)
    return targeted_curve, random_curve, targeted_auc, random_auc


def analyze_all():
    summary_rows = []
    curve_records = []

    for filename in GEXF_FILES:
        path = Path(filename)
        if not path.exists():
            print(f"[Warning] File not found: {filename}")
            continue

        print(f"Analyzing {filename}...")
        graph = nx.read_gexf(path)
        num_nodes = graph.number_of_nodes()
        num_edges = graph.number_of_edges()

        # Degree assortativity
        try:
            degree_assortativity = nx.degree_assortativity_coefficient(graph)
        except Exception:
            degree_assortativity = None

        # Degree centrality
        deg_centrality = nx.degree_centrality(graph) if num_nodes > 1 else {}
        max_deg_centrality = max(deg_centrality.values()) if deg_centrality else 0.0
        top_deg_node = max(deg_centrality.items(), key=lambda item: item[1])[0] if deg_centrality else None

        # Directed centralities (in/out) when applicable
        if graph.is_directed() and num_nodes > 1:
            in_centrality = nx.in_degree_centrality(graph)
            out_centrality = nx.out_degree_centrality(graph)
            max_in_centrality = max(in_centrality.values()) if in_centrality else 0.0
            top_in_node = max(in_centrality.items(), key=lambda item: item[1])[0] if in_centrality else None
            max_out_centrality = max(out_centrality.values()) if out_centrality else 0.0
            top_out_node = max(out_centrality.items(), key=lambda item: item[1])[0] if out_centrality else None
        else:
            max_in_centrality = None
            top_in_node = None
            max_out_centrality = None
            top_out_node = None

        # Betweenness centrality (sampled on large graphs for reasonable runtime)
        if num_nodes > 0:
            k_sample = min(num_nodes, 200) if num_nodes > 5000 else None
            bet_centrality = nx.betweenness_centrality(graph, k=k_sample, seed=42)
            max_bet_centrality = max(bet_centrality.values()) if bet_centrality else 0.0
            top_bet_node = max(bet_centrality.items(), key=lambda item: item[1])[0] if bet_centrality else None
        else:
            max_bet_centrality = 0.0
            top_bet_node = None

        # Robustness
        targeted_curve, random_curve, targeted_auc, random_auc = robustness_curves(
            graph, steps=10, random_trials=5, seed=42
        )

        for (frac_att, val_att), (_, val_rnd) in zip(targeted_curve, random_curve):
            curve_records.append({
                "file": filename,
                "fraction_removed": frac_att,
                "lcc_targeted_attack": val_att,
                "lcc_random_failure": val_rnd,
            })

        summary_rows.append({
            "file": filename,
            "nodes": num_nodes,
            "edges": num_edges,
            "degree_assortativity": round(degree_assortativity, 4) if degree_assortativity is not None else None,
            "max_deg_centrality": round(max_deg_centrality, 4),
            "top_deg_node": top_deg_node,
            "max_in_centrality": round(max_in_centrality, 4) if max_in_centrality is not None else None,
            "top_in_node": top_in_node,
            "max_out_centrality": round(max_out_centrality, 4) if max_out_centrality is not None else None,
            "top_out_node": top_out_node,
            "max_bet_centrality": round(max_bet_centrality, 4),
            "top_bet_node": top_bet_node,
            "robustness_auc_targeted": targeted_auc,
            "robustness_auc_random": random_auc,
        })

    df_summary = pd.DataFrame(summary_rows)
    df_curves = pd.DataFrame(curve_records)

    print("\n=== COMPARATIVE SUMMARY (ASSORTATIVITY, CENTRALITY, AND ROBUSTNESS) ===")
    print(df_summary.to_string(index=False))

    df_summary.to_csv("network_metrics_comparison.csv", index=False)
    df_curves.to_csv("network_robustness_curves.csv", index=False)
    print("\nSaved: network_metrics_comparison.csv and network_robustness_curves.csv")

    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Plot 1: Degree assortativity
        df_plot = df_summary.dropna(subset=["degree_assortativity"])
        axes[0].barh(df_plot["file"], df_plot["degree_assortativity"])
        axes[0].axvline(0, linestyle="--", linewidth=1)
        axes[0].set_title("Degree Assortativity")
        axes[0].set_xlabel("Assortativity Coefficient")

        # Plot 2: Robustness (AUC targeted attack vs random failure)
        x = range(len(df_summary))
        width = 0.38
        axes[1].bar(
            [i - width / 2 for i in x],
            df_summary["robustness_auc_targeted"],
            width=width,
            label="Targeted Attack",
        )
        axes[1].bar(
            [i + width / 2 for i in x],
            df_summary["robustness_auc_random"],
            width=width,
            label="Random Failure",
        )
        axes[1].set_xticks(list(x))
        axes[1].set_xticklabels(df_summary["file"], rotation=45, ha="right", fontsize=8)
        axes[1].set_title("Mean Robustness (Area Under Largest Component Curve)")
        axes[1].set_ylabel("Mean Remaining LCC Fraction")
        axes[1].legend()

        plt.tight_layout()
        plt.savefig("network_comparison.png", dpi=150)
        print("Saved: network_comparison.png")
    except ImportError:
        print("(Tip: install matplotlib to generate the comparison chart PNG.)")


if __name__ == "__main__":
    analyze_all()
