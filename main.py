import json
from collections import defaultdict
from pathlib import Path

import networkx as nx
from pyvis.network import Network

from classify_domains import build_classification
from domain_utils import extract_editorial_domains, json_loads

DATASET_DIR = Path('./dataset_telegram')
CLASSIFICATION_PATH = Path('./domain_classification.json')
TCO_CACHE_PATH = Path('./tco_cache.json')


def load_domain_classification():
    """Load reliable domain set from domain_classification.json, building it if absent."""
    if not CLASSIFICATION_PATH.exists():
        print(f"{CLASSIFICATION_PATH} not found. Running domain classification first...")
        payload = build_classification(
            cache_path=TCO_CACHE_PATH,
            output_path=CLASSIFICATION_PATH,
        )
    else:
        with open(CLASSIFICATION_PATH, 'r', encoding='utf-8') as f:
            payload = json.load(f)

    tco_cache = {}
    if TCO_CACHE_PATH.exists():
        with open(TCO_CACHE_PATH, 'r', encoding='utf-8') as f:
            tco_cache = json.load(f)

    reliable_domains = set(payload['reliable_domains'].keys())
    unreliable_domains = set(payload['unreliable_domains'].keys())
    return reliable_domains, unreliable_domains, tco_cache


class NetworkBuilder:
    """Stores and exports Networks A (Forwarding), B (Shared Audience), and C (Replies)."""

    def __init__(self, name, include_network_b=False):
        self.name = name
        self.include_network_b = include_network_b
        self.message_count = 0
        self.G_A = nx.DiGraph()
        self.G_C = nx.DiGraph()
        self.user_channels = defaultdict(set)
        self.G_B = nx.Graph()
        self.pending_replies = []

    def add_message(self, msg):
        self.message_count += 1
        channel_id = msg.get('channel_id')
        user_id = msg.get('user_id') or msg.get('from_id')

        # --- NETWORK A: Forwarding (Channels) ---
        forward_from = msg.get('forward_from')
        if forward_from and channel_id:
            if isinstance(forward_from, dict):
                source = str(
                    forward_from.get('channel_id')
                    or forward_from.get('id')
                    or forward_from
                )
            else:
                source = str(forward_from)
            target = str(channel_id)

            if self.G_A.has_edge(target, source):
                self.G_A[target][source]['weight'] += 1
            else:
                self.G_A.add_edge(target, source, weight=1)

        # --- NETWORK B: Shared Audience (Community 1 only) ---
        if self.include_network_b and user_id and channel_id:
            self.user_channels[f'u_{user_id}'].add(f'c_{channel_id}')

        # --- NETWORK C: Replies (Users) ---
        # Telegram schema stores the parent message_id in 'reply_to' (or user_id in 'reply_to_user_id')
        reply_to_user = msg.get('reply_to_user_id')
        reply_to_msg = msg.get('reply_to')
        if user_id and reply_to_user:
            self._add_reply_edge(f'u_{user_id}', f'u_{reply_to_user}')
        elif user_id and reply_to_msg:
            self.pending_replies.append((f'u_{user_id}', str(reply_to_msg)))

    def _add_reply_edge(self, u_author, u_replied):
        if self.G_C.has_edge(u_author, u_replied):
            self.G_C[u_author][u_replied]['weight'] += 1
        else:
            self.G_C.add_edge(u_author, u_replied, weight=1)

    def resolve_replies(self, msg_to_user):
        """Resolve deferred reply_to message IDs into user-to-user edges."""
        resolved = 0
        for u_author, parent_msg_id in self.pending_replies:
            parent_uid = msg_to_user.get(parent_msg_id)
            if parent_uid:
                self._add_reply_edge(u_author, f'u_{parent_uid}')
                resolved += 1
        total_pending = len(self.pending_replies)
        self.pending_replies.clear()
        return resolved, total_pending

    def finalize_network_b(self):
        if not self.include_network_b:
            return
        channel_pairs_count = defaultdict(int)
        for channels in self.user_channels.values():
            if len(channels) < 2:
                continue
            channels_list = sorted(channels)
            for i in range(len(channels_list)):
                for j in range(i + 1, len(channels_list)):
                    channel_pairs_count[(channels_list[i], channels_list[j])] += 1

        for (c1, c2), weight in channel_pairs_count.items():
            self.G_B.add_edge(c1, c2, weight=weight)

    def export(self):
        print(f"\n=== Exporting {self.name} ({self.message_count:,} messages) ===")
        self._export_single(self.G_A, 'A', 'Forwarding')
        self._export_single(self.G_C, 'C', 'Replies')

        if self.include_network_b:
            self.finalize_network_b()
            self._export_single(self.G_B, 'B', 'Audience')

    def _export_single(self, G, net_label, desc):
        gexf_path = f'{self.name}_network_{net_label}.gexf'
        html_path = f'{self.name}_network_{net_label}.html'
        nx.write_gexf(G, gexf_path)
        n_nodes = G.number_of_nodes()
        n_edges = G.number_of_edges()
        density = nx.density(G) if n_nodes > 1 else 0.0
        print(
            f"  Network {net_label} ({desc}): {n_nodes:,} nodes, "
            f"{n_edges:,} edges, density={density:.6f} -> {gexf_path}"
        )
        visualize_pyvis(G, html_path, f'{self.name} - Network {net_label} ({desc})')


def visualize_pyvis(G, html_file, title, max_nodes=150):
    """Generate an interactive HTML visualization of the top weighted-degree nodes."""
    if G.number_of_nodes() == 0:
        print(f"  [Warning] Empty graph for {html_file}. Skipping visualization.")
        return

    degrees = sorted(G.degree(weight='weight'), key=lambda x: x[1], reverse=True)
    top_nodes = [n for n, _ in degrees[:max_nodes]]
    subgraph = G.subgraph(top_nodes).copy()

    net = Network(
        height='750px',
        width='100%',
        bgcolor='#1e1e1e',
        font_color='white',
        directed=G.is_directed(),
    )
    net.from_nx(subgraph)

    for node in net.nodes:
        nid = node['id']
        degree = subgraph.degree(nid, weight='weight')
        node['size'] = 10 + (degree ** 0.5) * 4
        node['title'] = f'ID: {nid} | Weighted Degree: {degree}'

    for edge in net.edges:
        weight = edge.get('weight', 1)
        edge['value'] = weight
        edge['title'] = f'Weight: {weight}'

    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=150)
    net.save_graph(html_file)
    print(
        f"  Generated {html_file} ({subgraph.number_of_nodes()} of "
        f"{G.number_of_nodes():,} nodes shown)"
    )


def main():
    files = list(DATASET_DIR.glob('*.jsonl'))
    if len(files) != 1:
        raise FileNotFoundError(
            f'Expected 1 .jsonl file in {DATASET_DIR}, but found {len(files)}.'
        )
    dataset_path = files[0]

    print('Step 1: Loading cross-platform domain credibility classification...')
    reliable_domains, unreliable_domains, tco_cache = load_domain_classification()
    print(
        f'  Loaded {len(reliable_domains)} reliable domains and '
        f'{len(unreliable_domains):,} unreliable domains.'
    )

    com1_all = NetworkBuilder('community1_all', include_network_b=True)
    com2_no_urls = NetworkBuilder('community2_no_urls', include_network_b=False)
    com3_reliable_urls = NetworkBuilder('community3_reliable_urls', include_network_b=False)
    com4_unreliable_urls = NetworkBuilder('community4_unreliable_urls', include_network_b=False)

    msg_to_user = {}
    only_social_count = 0

    print(f'\nStep 2: Streaming Telegram dataset ({dataset_path.name})...')
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f, 1):
            msg = json_loads(line)

            mid = msg.get('message_id')
            uid = msg.get('user_id') or msg.get('from_id')
            if mid and uid:
                msg_to_user[mid] = uid

            text = msg.get('text_content') or msg.get('text') or msg.get('message') or ''
            all_urls, editorial_domains, _ = extract_editorial_domains(
                text, msg.get('media_url'), tco_cache=tco_cache
            )

            # 1. Community 1: All messages (Networks A, B, and C)
            com1_all.add_message(msg)

            # 2. Community 2: Posts WITHOUT any URLs (Networks A and C)
            if not all_urls:
                com2_no_urls.add_message(msg)
            elif not editorial_domains:
                # Messages containing only social/UGC platform links (e.g. t.me, youtube.com)
                only_social_count += 1
            elif editorial_domains & reliable_domains:
                # 3. Community 3: Posts citing reliable / popular domains from Twitter
                com3_reliable_urls.add_message(msg)
            else:
                # 4. Community 4: Posts citing unreliable / niche / less popular domains
                com4_unreliable_urls.add_message(msg)

            if idx % 1_000_000 == 0:
                print(f'  Processed {idx:,} Telegram messages...')

    print(f'  Skipped {only_social_count:,} social-platform-only messages from C3/C4.')

    print('\nStep 3: Resolving reply chains for Network C...')
    communities = [
        com1_all,
        com2_no_urls,
        com3_reliable_urls,
        com4_unreliable_urls,
    ]
    for com in communities:
        resolved, total_pending = com.resolve_replies(msg_to_user)
        print(f'  {com.name}: resolved {resolved:,}/{total_pending:,} replies')

    print('\nStep 4: Exporting GEXF files and PyVis HTML visualizations...')
    for com in communities:
        com.export()


if __name__ == '__main__':
    main()
