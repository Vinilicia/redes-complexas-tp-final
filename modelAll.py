import json
import re
from urllib.parse import urlparse
from collections import defaultdict, Counter
import networkx as nx
from pyvis.network import Network

caminho_dataset = '/run/media/vinilicia/867E088B7E087669/Linux - Vinicius/telegram-vaccine-info-disorder-dataset-2020-2025.jsonl'
url_pattern = re.compile(r'https?://[^\s<>"]+|www\.[^\s<>"]+')

def extrair_dominios(msg):
    """Extrai os domínios (ex: youtube.com, rumble.com) presentes no post."""
    texto = msg.get('text') or msg.get('message') or ''
    media_url = msg.get('media_url')
    
    urls = set(url_pattern.findall(str(texto)))
    if media_url:
        urls.add(str(media_url))
        
    dominios = set()
    for u in urls:
        if not u.startswith('http'):
            u = 'http://' + u
        try:
            netloc = urlparse(u).netloc.lower()
            if netloc.startswith('www.'):
                netloc = netloc[4:]
            if netloc:
                dominios.add(netloc)
        except Exception:
            pass
    return dominios

# ==============================================================================
# PASSO 1: Mapear a frequência dos domínios (URLs) em todo o dataset
# ==============================================================================
print("Passo 1: Contabilizando frequência das URLs...")
contagem_dominios = Counter()

with open(caminho_dataset, 'r', encoding='utf-8') as f:
    for line in f:
        msg = json.loads(line)
        dominios = extrair_dominios(msg)
        for d in dominios:
            contagem_dominios[d] += 1

# Define o corte entre "URLs mais famosas" e "URLs menos famosas"
# Exemplo: Top 20 domínios mais citados são considerados "famosos" (ajuste conforme necessário)
TOP_N = 20
dominios_famosos = {dom for dom, _ in contagem_dominios.most_common(TOP_N)}

print(f"Total de domínios únicos encontrados: {len(contagem_dominios)}")
print(f"Top {TOP_N} domínios mais famosos: {list(dominios_famosos)[:10]}...")

# ==============================================================================
# PASSO 2: Classe/Estrutura para armazenar as redes de cada comunidade
# ==============================================================================
class ConstrutorRedes:
    def __init__(self, nome, incluir_rede_b=False):
        self.nome = nome
        self.incluir_rede_b = incluir_rede_b
        self.G_A = nx.DiGraph()
        self.G_C = nx.DiGraph()
        self.user_channels = defaultdict(set)
        self.G_B = nx.Graph()

    def adicionar_mensagem(self, msg):
        channel_id = msg.get('channel_id')
        user_id = msg.get('user_id') or msg.get('from_id')

        # --- REDE A: Encaminhamentos (Canais) ---
        forward_from = msg.get('forward_from')
        if forward_from and channel_id:
            # Trata caso forward_from venha como dicionário ou valor direto
            if isinstance(forward_from, dict):
                origem = str(forward_from.get('channel_id') or forward_from.get('id') or forward_from)
            else:
                origem = str(forward_from)
            destino = str(channel_id)

            if self.G_A.has_edge(destino, origem):
                self.G_A[destino][origem]['weight'] += 1
            else:
                self.G_A.add_edge(destino, origem, weight=1)

        # --- REDE B: Audiência Compartilhada (Apenas Comunidade 1) ---
        if self.incluir_rede_b and user_id and channel_id:
            self.user_channels[f"u_{user_id}"].add(f"c_{channel_id}")

        # --- REDE C: Respostas (Usuários) ---
        reply_to_user = msg.get('reply_to_user_id')
        if reply_to_user and user_id:
            u_autor = f"u_{user_id}"
            u_respondido = f"u_{reply_to_user}"
            if self.G_C.has_edge(u_autor, u_respondido):
                self.G_C[u_autor][u_respondido]['weight'] += 1
            else:
                self.G_C.add_edge(u_autor, u_respondido, weight=1)

    def finalizar_rede_b(self):
        if not self.incluir_rede_b:
            return
        channel_pairs_count = defaultdict(int)
        for user, channels in self.user_channels.items():
            channels_list = list(channels)
            for i in range(len(channels_list)):
                for j in range(i + 1, len(channels_list)):
                    c1, c2 = sorted([channels_list[i], channels_list[j]])
                    channel_pairs_count[(c1, c2)] += 1

        for (c1, c2), weight in channel_pairs_count.items():
            self.G_B.add_edge(c1, c2, weight=weight)

    def exportar(self):
        nx.write_gexf(self.G_A, f"{self.nome}_rede_A.gexf")
        nx.write_gexf(self.G_C, f"{self.nome}_rede_C.gexf")
        visualizar_pyvis(self.G_A, f"{self.nome}_rede_A.html", f"{self.nome} - Rede A (Encaminhamentos)")
        visualizar_pyvis(self.G_C, f"{self.nome}_rede_C.html", f"{self.nome} - Rede C (Respostas)")

        if self.incluir_rede_b:
            self.finalizar_rede_b()
            nx.write_gexf(self.G_B, f"{self.nome}_rede_B.gexf")
            visualizar_pyvis(self.G_B, f"{self.nome}_rede_B.html", f"{self.nome} - Rede B (Audiência)")

def visualizar_pyvis(G, arquivo_html, titulo, max_nos=150):
    """Gera visualização interativa em HTML filtrando os nós mais relevantes para não travar o navegador."""
    if G.number_of_nodes() == 0:
        print(f"[Aviso] Grafo vazio para {arquivo_html}. Pulando visualização.")
        return

    # Seleciona os 'max_nos' com maior grau ponderado (mais conexões/peso)
    graus = sorted(G.degree(weight='weight'), key=lambda x: x[1], reverse=True)
    nos_top = [n for n, _ in graus[:max_nos]]
    subgrafo = G.subgraph(nos_top).copy()

    net = Network(height="750px", width="100%", bgcolor="#1e1e1e", font_color="white", directed=G.is_directed())
    net.from_nx(subgrafo)
    
    # Ajusta tamanho dos nós pelo grau de forma escalonada e visível
    for node in net.nodes:
        nid = node['id']
        grau = subgrafo.degree(nid, weight='weight')
        
        # Define um tamanho mínimo e escala o tamanho baseado no grau
        # (Você pode ajustar o multiplicador '0.5' ou a raiz quadrada se a diferença for muito drástica)
        tamanho_base = 10
        node['size'] = tamanho_base + (grau ** 0.5) * 4  
        
        node['title'] = f"ID: {nid} | Grau Ponderado: {grau}"

    for edge in net.edges:
        peso = edge.get('weight', 1)
        edge['value'] = peso
        edge['title'] = f"Peso: {peso}"

    # Física Barnes-Hut para estabilizar redes médias rapidamente
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=150)
    net.save_graph(arquivo_html)
    print(f"Gerado: {arquivo_html} ({subgrafo.number_of_nodes()} nós exibidos de {G.number_of_nodes()} totais)")

# ==============================================================================
# PASSO 3: Processar o dataset separando nas 4 comunidades
# ==============================================================================
com1_todos = ConstrutorRedes("comunidade1_todos", incluir_rede_b=True)
com2_sem_url = ConstrutorRedes("comunidade2_sem_url", incluir_rede_b=False)
com3_urls_famosas = ConstrutorRedes("comunidade3_urls_famosas", incluir_rede_b=False)
com4_urls_menos_famosas = ConstrutorRedes("comunidade4_urls_menos_famosas", incluir_rede_b=False)

print("\nPasso 2: Construindo grafos das 4 comunidades...")
with open(caminho_dataset, 'r', encoding='utf-8') as f:
    for line in f:
        msg = json.loads(line)
        dominios = extrair_dominios(msg)

        # 1. Comunidade 1: Todos os dados (Redes A, B e C)
        com1_todos.adicionar_mensagem(msg)

        # 2. Comunidade 2: Apenas posts SEM URL (Redes A e C)
        if not dominios:
            com2_sem_url.adicionar_mensagem(msg)
        else:
            # Verifica se o post contém algum domínio famoso
            if dominios & dominios_famosos:
                # 3. Comunidade 3: Posts com URLs mais famosas (Redes A e C)
                com3_urls_famosas.adicionar_mensagem(msg)
            else:
                # 4. Comunidade 4: Posts com URLs menos famosas (Redes A e C)
                com4_urls_menos_famosas.adicionar_mensagem(msg)

# ==============================================================================
# PASSO 4: Exportar GEXF e HTML (PyVis)
# ==============================================================================
print("\nPasso 3: Exportando arquivos GEXF e visualizações PyVis...")
for com in [com1_todos, com2_sem_url, com3_urls_famosas, com4_urls_menos_famosas]:
    com.exportar()
