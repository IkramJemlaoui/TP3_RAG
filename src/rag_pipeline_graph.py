# src/rag_pipeline_graph.py

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama

from langchain_core.retrievers import BaseRetriever
from langchain.schema import Document
from pydantic import Field
from typing import List, Any

import spacy
import networkx as nx


def build_graph_from_documents(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    chunks = splitter.split_documents(documents)

    # add chunk ids
    for i, doc in enumerate(chunks):
        doc.metadata["chunk_id"] = f"chunk_{i}"

    nlp = spacy.load("en_core_web_sm")
    G = nx.Graph()

    for doc in chunks:
        chunk_id = doc.metadata["chunk_id"]
        text = doc.page_content

        G.add_node(chunk_id, type="chunk", text=text, metadata=doc.metadata)

        spacy_doc = nlp(text)
        entities = {ent.text.strip() for ent in spacy_doc.ents}
        for ent in entities:
            ent_id = f"ent::{ent}"
            if ent_id not in G:
                G.add_node(ent_id, type="entity", name=ent)
            G.add_edge(chunk_id, ent_id)

    return G, chunks, nlp


class GraphRAGRetriever(BaseRetriever):
    db: Any = Field(...)
    G: Any = Field(...)
    nlp: Any = Field(...)
    chunks: List[Document] = Field(...)
    seed_k: int = Field(default=5)
    max_neighbors: int = Field(default=10)

    def _get_relevant_documents(self, query: str) -> List[Document]:
        seed_results = self.db.similarity_search(query, k=self.seed_k)

        seed_ids = {
            doc.metadata.get("chunk_id")
            for doc in seed_results
            if doc.metadata.get("chunk_id") is not None
        }

        spacy_doc = self.nlp(query)
        query_entities = {f"ent::{ent.text.strip()}" for ent in spacy_doc.ents}
        entity_nodes = [e for e in query_entities if e in self.G]

        expanded_chunk_ids = set()

        for cid in seed_ids:
            if cid in self.G:
                for nbr in self.G.neighbors(cid):
                    if self.G.nodes[nbr].get("type") == "entity":
                        for nbr2 in self.G.neighbors(nbr):
                            if self.G.nodes[nbr2].get("type") == "chunk":
                                expanded_chunk_ids.add(nbr2)

        for ent_node in entity_nodes:
            for nbr in self.G.neighbors(ent_node):
                if self.G.nodes[nbr].get("type") == "chunk":
                    expanded_chunk_ids.add(nbr)

        expanded_chunk_ids = list(expanded_chunk_ids)[: self.max_neighbors]

        id_to_doc = {c.metadata["chunk_id"]: c for c in self.chunks}
        final_docs = list(seed_results)

        for cid in expanded_chunk_ids:
            doc = id_to_doc.get(cid)
            if doc and doc not in final_docs:
                final_docs.append(doc)

        return final_docs

    async def _aget_relevant_documents(self, query: str) -> List[Document]:
        return self._get_relevant_documents(query)


def build_graph_rag(pdf_path: str):
    print(f" Loading PDF for GraphRAG: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    print(" Building knowledge graph...")
    G, chunks, nlp = build_graph_from_documents(documents)

    print(" Generating embeddings with nomic-embed-text model (GraphRAG)")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma.from_documents(chunks, embeddings)

    retriever = GraphRAGRetriever(
        db=db,
        G=G,
        nlp=nlp,
        chunks=chunks,
        seed_k=5,
        max_neighbors=10,
    )

    print(" Creating GraphRAG RetrievalQA pipeline with Mistral...")
    qa_chain = RetrievalQA.from_chain_type(
        llm=Ollama(model="mistral:7b-instruct-q4_K_M"),
        retriever=retriever,
    )

    print(" GraphRAG pipeline ready!")
    return qa_chain
