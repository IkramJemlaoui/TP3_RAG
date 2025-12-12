from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
import os
import hashlib
from langchain_core.retrievers import BaseRetriever      
from langchain.schema import Document   
from typing import List, Any
from pydantic import Field


def build_rag(pdf_path: str):

    print(" Loading PDF ")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"📄 PDF loaded: {len(documents)} pages")

    total_pages = len(loader.load())
    if len(documents) != total_pages:
      print(f"⚠️ Warning: {len(documents)}/{total_pages} pages loaded!")

    print("Text splitting into chunks")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    texts = splitter.split_documents(documents)
    print("Text splitting into chunks")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    texts = splitter.split_documents(documents)

    print(" Generating embeddings with nomic-embed-text model")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # Always build a fresh vector store for the currently uploaded PDF
    db = Chroma.from_documents(texts, embeddings)


    
    class ThresholdRetriever(BaseRetriever):
    
        db: Any = Field(...)
        threshold: float = Field(default=0.35)

        def _get_relevant_documents(self, query: str) -> List[Document]:
            results = self.db.similarity_search_with_score(query, k=5)
            filtered_docs = []
            for doc, score in results:
                if score >= self.threshold:
                    print(f"Keeping chunk (score={score:.3f}): {doc.page_content[:100]}...")
                    filtered_docs.append(doc)
                else:
                    print(f" Ignoring chunk (score={score:.3f}) — below threshold.")
            return filtered_docs

        async def _aget_relevant_documents(self, query: str) -> List[Document]:
            """Async version required by LangChain"""
            return self._get_relevant_documents(query)
    retriever = ThresholdRetriever(db=db, threshold=0.35)   

    print(" Creating RetrievalQA pipeline with Mistral LLM...")
    qa_chain = RetrievalQA.from_chain_type(
        llm=Ollama(model="mistral:7b-instruct-q4_K_M"),
        retriever=retriever
    )


    print(" RAG pipeline ready!")
    return qa_chain
