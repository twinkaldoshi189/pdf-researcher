"""PDF Researcher - Main application."""
import os
import sys
import warnings
import shutil

# Disable ChromaDB telemetry and suppress warnings before importing other modules
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY_IMPL"] = "none"
warnings.filterwarnings("ignore", category=UserWarning, module="chromadb")
warnings.filterwarnings("ignore", message=".*telemetry.*")

from suppress_telemetry import SuppressTelemetry
from pdf_processor import PDFProcessor
from vector_store import VectorStore
from hr_agent import PDFAgent


def get_last_processed_pdf() -> str:
    """Get the path of the last processed PDF.

    Returns:
        Path to last processed PDF, or empty string if none
    """
    pdf_tracker_file = "./chroma_db/last_pdf.txt"
    if os.path.exists(pdf_tracker_file):
        with open(pdf_tracker_file, 'r') as f:
            return f.read().strip()
    return ""


def save_current_pdf(pdf_path: str):
    """Save the current PDF path for future reference.

    Args:
        pdf_path: Path to the current PDF
    """
    os.makedirs("./chroma_db", exist_ok=True)
    pdf_tracker_file = "./chroma_db/last_pdf.txt"
    with open(pdf_tracker_file, 'w') as f:
        f.write(os.path.abspath(pdf_path))


def clear_vector_database():
    """Clear the existing vector database."""
    chroma_db_path = "./chroma_db"
    if os.path.exists(chroma_db_path):
        shutil.rmtree(chroma_db_path)
        print("🔄 Detected different PDF - clearing old database...")



def print_banner():
    """Print application banner."""
    print("\n" + "=" * 60)
    print("       PDF RESEARCHER")
    print("=" * 60)
    print("Ask questions about your PDF documents.")
    print("Type 'quit' or 'exit' to end the session.\n")


def print_sources(source_documents):
    """Print source information from retrieved documents."""
    if source_documents:
        print("\n📄 Sources:")
        seen_pages = set()
        for doc in source_documents:
            page = doc.metadata.get('page', 'Unknown')
            if page not in seen_pages:
                print(f"  - Page {page}")
                seen_pages.add(page)


def main():
    """Main application entry point."""
    # Check for PDF file path
    if len(sys.argv) < 2:
        print("❌ Error: Please provide the path to your PDF file.")
        print("\nUsage: python main.py <path_to_document.pdf> [ollama_model]")
        print("Example: python main.py document.pdf")
        print("Example: python main.py document.pdf llama3")
        print("\nDefault model: llama2")
        sys.exit(1)

    pdf_path = sys.argv[1]
    ollama_model = sys.argv[2] if len(sys.argv) > 2 else "llama2"

    if not os.path.exists(pdf_path):
        print(f"❌ Error: PDF file not found: {pdf_path}")
        sys.exit(1)

    # Check if we're using a different PDF and clear database if needed
    current_pdf_abs = os.path.abspath(pdf_path)
    last_pdf = get_last_processed_pdf()

    if last_pdf and last_pdf != current_pdf_abs:
        clear_vector_database()

    print("\n🚀 Initializing PDF Researcher with Ollama...")
    print(f"📋 Model: {ollama_model}")
    print(f"📄 Document: {os.path.basename(pdf_path)}")
    print("\n⚠️  Make sure Ollama is installed and running:")
    print("   - Install: https://ollama.ai/download")
    print(f"   - Run: ollama pull {ollama_model}")

    # Initialize components
    pdf_processor = PDFProcessor(chunk_size=800, chunk_overlap=150)

    with SuppressTelemetry():
        vector_store = VectorStore()
        agent = PDFAgent(model=ollama_model)

        # Load or create vector store
        if not vector_store.load_vectorstore():
            print("\n📖 Processing PDF document...")
            documents = pdf_processor.load_pdf(pdf_path)
            vector_store.create_vectorstore(documents)
            save_current_pdf(pdf_path)
        else:
            # If loaded existing, make sure we save current PDF
            save_current_pdf(pdf_path)

        # Set up QA chain
        retriever = vector_store.get_retriever(k=5)
        agent.setup_qa_chain(retriever)

    print("\n✓ System ready!")
    print_banner()

    # Interactive chat loop
    while True:
        try:
            question = input("You: ").strip()

            if not question:
                continue

            if question.lower() in ['quit', 'exit', 'q']:
                print("\nThank you for using PDF Researcher. Goodbye! 👋\n")
                break

            print("\n🤔 Thinking...\n")

            with SuppressTelemetry():
                result = agent.ask(question)

            print(f"Assistant: {result['answer']}")
            print_sources(result['source_documents'])
            print("\n" + "-" * 60 + "\n")

        except KeyboardInterrupt:
            print("\n\nSession interrupted. Goodbye! 👋\n")
            break
        except Exception as e:
            print(f"\n❌ Error: {str(e)}\n")


if __name__ == "__main__":
    main()
