import matplotlib.pyplot as plt
import networkx as nx

from langchain_community.document_loaders import PyPDFLoader
from rag_pipeline_graph import build_graph_from_documents


PDF_PATH = "data/mon_doc_.pdf"   # ← use any PDF you want


# 1. Load PDF
loader = PyPDFLoader(PDF_PATH)
documents = loader.load()

# 2. Build graph in memory (same logic as GraphRAG)
G, chunks, nlp = build_graph_from_documents(documents)


# 3. Choose how many nodes to display (graph may be huge)
N = 40  # show only first 40 nodes for clarity
sub_nodes = list(G.nodes())[:N]
H = G.subgraph(sub_nodes)


# 4. Draw it
pos = nx.spring_layout(H, seed=42)  # layout
plt.figure(figsize=(12, 10))

chunk_nodes = [n for n, d in H.nodes(data=True) if d.get("type") == "chunk"]
entity_nodes = [n for n, d in H.nodes(data=True) if d.get("type") == "entity"]

nx.draw_networkx_nodes(H, pos, nodelist=chunk_nodes, node_color="lightblue", node_size=600)
nx.draw_networkx_nodes(H, pos, nodelist=entity_nodes, node_color="orange", node_shape="s", node_size=600)
nx.draw_networkx_edges(H, pos, alpha=0.3)

nx.draw_networkx_labels(H, pos, font_size=7)

plt.title("GraphRAG Knowledge Graph (Partial View)")
plt.axis("off")
plt.show()
