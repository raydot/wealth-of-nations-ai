import os
from dotenv import load_dotenv

load_dotenv()

# Configuration settings for the LangChain document query application
DATA_DIRECTORY = "data"
VECTOR_STORE_PATH = "vector_store"  # Path to store the vectorized data
CHUNK_SIZE = 512  # Size of each document chunk
CHUNK_OVERLAP = 100  # Overlap between chunks
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = "text-embedding-ada-002"  # Model used for embedding documents
CHAT_MODEL = "gpt-3.5-turbo"
SIMILARITY_THRESHOLD = 0.7  # Threshold for considering document similarity
TOP_K_RESULTS = 5