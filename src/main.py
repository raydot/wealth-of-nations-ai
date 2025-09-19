import os
import sys
import shutil

# Add parent directory to Python path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from document_processor import DocumentProcessor
from vector_store import VectorStore
from query_engine import QueryEngine
from config import DATA_DIRECTORY, VECTOR_STORE_PATH

def main():
    print("=== Adam Smith's Wealth of Nations Query System ===\n")
    
    # Initialize components
    document_processor = DocumentProcessor(DATA_DIRECTORY)
    vector_store = VectorStore()
    
    # Check if vector store exists and load/create as needed
    if os.path.exists(VECTOR_STORE_PATH):
        print("Loading existing vector store...")
        try:
            vector_store.load_vectorstore()
            test_results = vector_store.similarity_search("test", k=1)
            print(f"Vector store loaded successfully!")
        except Exception as e:
            print(f"Error loading vector store: {e}")
            return
    else:
        print("Creating new vector store...")
        chunks = document_processor.process_documents()
        if chunks:
            print("Creating vector embeddings...")
            try:
                vector_store.create_vectorstore(chunks)
                print("Vector store created successfully!")
            except Exception as create_error:
                print(f"Error creating vector store: {create_error}")
                return
        else:
            print("Error: No document chunks to vectorize!")
            return
    
    # Initialize query engine with conversation memory
    query_engine = QueryEngine(vector_store)
    
    print("\nReady for an ongoing conversation about Adam Smith's Wealth of Nations!")
    print("I'll remember our discussion as we go along.")
    print("\nCommands:")
    print("  - Ask any question about the text")
    print("  - Type 'clear' to reset conversation memory")
    print("  - Type 'memory' to see conversation summary") 
    print("  - Type 'exit' to quit\n")
    
    while True:
        question = input("Your question: ")
        
        if question.lower() in ['exit', 'quit', 'q']:
            print("Goodbye! It's been a pleasure discussing Smith with you.")
            break
        elif question.lower() == 'clear':
            query_engine.clear_memory()
            continue
        elif question.lower() == 'memory':
            print(query_engine.get_memory_summary())
            continue
        elif not question.strip():
            continue
        
        try:
            print("\nSearching for relevant passages...")
            result = query_engine.query(question)
            response = query_engine.format_response(result)
            print(f"\n{response}")
            print("-" * 80 + "\n")
            
        except Exception as e:
            print(f"Error processing query: {e}")

if __name__ == "__main__":
    main()