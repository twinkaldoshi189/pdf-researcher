"""PDF processing module for HR policy documents."""
from typing import List
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document


class PDFProcessor:
    """Handles PDF loading and text chunking."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """Initialize PDF processor with chunking parameters.

        Args:
            chunk_size: Size of text chunks in characters
            chunk_overlap: Overlap between chunks in characters
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )

    def load_pdf(self, pdf_path: str) -> List[Document]:
        """Load and process a PDF file into document chunks.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            List of Document objects containing text chunks
        """
        try:
            reader = PdfReader(pdf_path)
            text_content = []

            # Extract text from each page
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text()
                if text.strip():
                    text_content.append({
                        'text': text,
                        'page': page_num
                    })

            # Create documents with metadata
            documents = []
            for item in text_content:
                doc = Document(
                    page_content=item['text'],
                    metadata={'page': item['page'], 'source': pdf_path}
                )
                documents.append(doc)

            # Split documents into chunks
            chunked_documents = self.text_splitter.split_documents(documents)

            print(f"✓ Loaded {len(reader.pages)} pages from PDF")
            print(f"✓ Created {len(chunked_documents)} text chunks")

            return chunked_documents

        except FileNotFoundError:
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        except Exception as e:
            raise Exception(f"Error processing PDF: {str(e)}")
