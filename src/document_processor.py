import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain.schema import Document
from config import CHUNK_SIZE, CHUNK_OVERLAP

class DocumentProcessor:
    def __init__(self, data_directory):
        self.data_directory = data_directory
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
        )

    def load_documents(self):
        documents = []
        
        # Look for the main document in the project root
        wealth_path = "wealth_of_nations_guetenberg.txt"
        if os.path.exists(wealth_path):
            print(f"Found main document at: {wealth_path}")
            loader = TextLoader(wealth_path, encoding='utf-8')
            documents.extend(loader.load())
        
        # Also look in the data directory
        if os.path.exists(self.data_directory):
            print(f"Checking data directory: {self.data_directory}")
            for filename in os.listdir(self.data_directory):
                if filename.endswith('.txt'):
                    filepath = os.path.join(self.data_directory, filename)
                    print(f"Found document: {filepath}")
                    loader = TextLoader(filepath, encoding='utf-8')
                    documents.extend(loader.load())
        else:
            print(f"Data directory does not exist: {self.data_directory}")
        
        if not documents:
            print("No documents found! Please check file locations.")
            print(f"Looking for files in:")
            print(f"  1. Current directory: wealth_of_nations_guetenberg.txt")
            print(f"  2. Data directory: {self.data_directory}/*.txt")
        
        return documents

    def split_documents(self, documents):
        """Split documents into chunks - returns Document objects, not strings"""
        return self.text_splitter.split_documents(documents)

    def process_documents(self):
        """Load and process documents, returning Document objects"""
        documents = self.load_documents()
        if not documents:
            raise FileNotFoundError("No documents found to process")
        
        chunks = self.split_documents(documents)
        print(f"Loaded {len(documents)} documents and created {len(chunks)} chunks")
        
        # Verify we have Document objects
        if chunks and hasattr(chunks[0], 'page_content'):
            print("✓ Document chunks created successfully")
        else:
            print("✗ Error: chunks are not Document objects")
        
        return chunks