import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from config import OPENAI_API_KEY, EMBEDDING_MODEL, VECTOR_STORE_PATH

class VectorStore:
    def __init__(self, embedding_model=None):
        self.embedding_model = embedding_model or EMBEDDING_MODEL
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=OPENAI_API_KEY,
            model=self.embedding_model
        )
        self.vectorstore = None

    def create_vectorstore(self, documents):
        """Create a new vector store from documents"""
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=VECTOR_STORE_PATH
        )
        # Note: persist() is no longer needed in newer versions - data is auto-persisted
        return self.vectorstore

    def load_vectorstore(self):
        """Load existing vector store"""
        self.vectorstore = Chroma(
            persist_directory=VECTOR_STORE_PATH,
            embedding_function=self.embeddings
        )
        return self.vectorstore

    def similarity_search(self, query, k=5):
        """Search for similar documents"""
        if not self.vectorstore:
            raise ValueError("Vector store not initialized")
        return self.vectorstore.similarity_search(query, k=k)

    def similarity_search_with_score(self, query, k=5):
        """Search for similar documents with similarity scores"""
        if not self.vectorstore:
            raise ValueError("Vector store not initialized")
        return self.vectorstore.similarity_search_with_score(query, k=k)