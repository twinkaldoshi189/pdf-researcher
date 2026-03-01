"""Vector store module for document embeddings and retrieval."""
import os
from typing import List
from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Disable ChromaDB telemetry to avoid telemetry errors
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY_IMPL"] = "none"


class VectorStore:
    """Handles document embeddings and similarity search."""

    def __init__(self, persist_directory: str = "./chroma_db", model_name: str = "all-MiniLM-L6-v2"):
        """Initialize vector store with local embeddings.

        Args:
            persist_directory: Directory to persist the vector database
            model_name: HuggingFace model name for embeddings (default: all-MiniLM-L6-v2)
        """
        print(f"Loading embedding model: {model_name}...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'}
        )
        self.persist_directory = persist_directory
        self.vectorstore = None

    def create_vectorstore(self, documents: List[Document]) -> None:
        """Create vector store from documents.

        Args:
            documents: List of Document objects to embed
        """
        print("Creating embeddings and vector store...")
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        print("✓ Vector store created and persisted")

    def load_vectorstore(self) -> bool:
        """Load existing vector store from disk.

        Returns:
            True if successfully loaded AND contains data, False otherwise
        """
        try:
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )

            # Check if the database actually has documents
            try:
                # Try to get collection count
                collection = self.vectorstore._collection
                count = collection.count()

                if count == 0:
                    print("⚠️  Empty vector store found - will rebuild")
                    return False

                print(f"✓ Loaded existing vector store ({count} chunks)")
                return True
            except:
                # If we can't get count, assume empty
                return False

        except Exception:
            return False

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Search for similar documents based on query.

        Args:
            query: Search query
            k: Number of results to return

        Returns:
            List of most similar documents
        """
        if not self.vectorstore:
            raise ValueError("Vector store not initialized. Load or create one first.")

        return self.vectorstore.similarity_search(query, k=k)

    def get_retriever(self, k: int = 4):
        """Get a retriever interface for the vector store.

        Args:
            k: Number of results to return

        Returns:
            Retriever object
        """
        if not self.vectorstore:
            raise ValueError("Vector store not initialized. Load or create one first.")

        return self.vectorstore.as_retriever(search_kwargs={"k": k})
