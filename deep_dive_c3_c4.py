import json
from collections import Counter
from pathlib import Path

import networkx as nx
import pandas as pd

from domain_utils import extract_editorial_domains, json_loads

TARGETS = [
    ("community3_reliable_urls", "community3_reliable_urls_network_A.gexf", "community3_reliable_urls_network_C.gexf"),
    ("community4_unreliable_urls", "community4_unreliable_urls_network_A.gexf", "community4_unreliable_urls_network_C.gexf"),
]


def top_nodes_table(G, net_name, top_k=10):
    if G.number_of_nodes() == 0:
        return pd.DataFrame()

    in_deg = dict(G.in_degree()) if G.is_directed() else dict(G.degree())
    out_deg = dict(G.out_degree()) if G.is_directed() else dict(G.degree())
    weighted_deg = dict(G.degree(weight="weight"))
    betweenness = nx.betweenness_centrality(G, k=min(G.number_of_nodes(), 200), seed=42)

    rows = []
    for node in G.nodes():
        rows.append({
            "network": net_name,
            "node": node,
            "weighted_degree": weighted_deg.get(node, 0),
            "in_degree": in_deg.get(node, 0),
            "out_degree": out_deg.get(node, 0),
            "betweenness": round(betweenness.get(node, 0.0), 6),
        })

    df = pd.DataFrame(rows)
    return df.sort_values(by=["weighted_degree", "out_degree", "in_degree"], ascending=False).head(top_k)


def summarize_domains(
    telegram_jsonl=Path("./dataset_telegram/telegram-vaccine-info-disorder-dataset-2020-2025.jsonl"),
    classification_path=Path("./domain_classification.json"),
    tco_cache_path=Path("./tco_cache.json"),
):
    if not classification_path.exists() or not telegram_jsonl.exists():
        print("[Info] Classification or Telegram JSONL not found; skipping domain breakdown.")
        return

    with open(classification_path, "r", encoding="utf-8") as f:
        clf = json.load(f)
    reliable_set = set(clf.get("reliable_domains", {}).keys())

    tco_cache = {}
    if tco_cache_path.exists():
        with open(tco_cache_path, "r", encoding="utf-8") as f:
            tco_cache = json.load(f)

    c3_domains = Counter()
    c4_domains = Counter()

    with open(telegram_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            msg = json_loads(line)
            text = msg.get("text_content") or msg.get("text") or msg.get("message") or ""
            _, editorial_domains, _ = extract_editorial_domains(
                text, msg.get("media_url"), tco_cache=tco_cache
            )
            if not editorial_domains:
                continue
            if editorial_domains & reliable_set:
                for d in editorial_domains & reliable_set:
                    c3_domains[d] += 1
            else:
                for d in editorial_domains:
                    c4_domains[d] += 1

    print("\n=== TOP 15 DOMAINS IN COMMUNITY 3 (RELIABLE) ===")
    for dom, cnt in c3_domains.most_common(15):
        print(f"  {dom}: {cnt:,}")

    print("\n=== TOP 15 DOMAINS IN COMMUNITY 4 (UNRELIABLE) ===")
    for dom, cnt in c4_domains.most_common(15):
        print(f"  {dom}: {cnt:,}")


def main():
    all_tops = []
    for com_name, path_a, path_c in TARGETS:
        for label, gpath in [("A_forwarding", path_a), ("C_replies", path_c)]:
            p = Path(gpath)
            if not p.exists():
                continue
            G = nx.read_gexf(p)
            weights = [data.get("weight", 1) for _, _, data in G.edges(data=True)]
            mean_w = sum(weights) / len(weights) if weights else 0.0
            max_w = max(weights) if weights else 0
            print(
                f"[{com_name} | {label}] nodes={G.number_of_nodes():,}, "
                f"edges={G.number_of_edges():,}, mean_weight={mean_w:.2f}, max_weight={max_w}"
            )
            top_df = top_nodes_table(G, f"{com_name}_{label}", top_k=10)
            top_df.insert(0, "community", com_name)
            all_tops.append(top_df)

    if all_tops:
        out_df = pd.concat(all_tops, ignore_index=True)
        out_df.to_csv("c3_c4_top_nodes.csv", index=False)
        print("\nSaved: c3_c4_top_nodes.csv")

    summarize_domains()


if __name__ == "__main__":
    main()
