# PDF Researcher

An AI-powered assistant that answers questions about your PDF documents using RAG (Retrieval Augmented Generation) with local LLMs via Ollama.

## Features

- 📄 PDF document processing and text extraction
- 🔍 Vector similarity search for accurate information retrieval
- 🤖 Local LLM powered question answering (no API costs!)
- 💾 Persistent vector database (only processes PDF once)
- 🖥️ Simple command-line interface
- 📚 Source citation with page numbers
- 🔒 100% private - all processing happens locally

## Prerequisites

- Python 3.8 or higher
- Ollama installed and running

## Installation

### 1. Install Ollama

Download and install Ollama from https://ollama.ai/download

After installation, pull a model (llama2 is recommended to start):

```bash
ollama pull llama2
```

Other good models to try:
- `ollama pull llama3` (better quality, larger)
- `ollama pull mistral` (fast and capable)
- `ollama pull phi3` (small and efficient)

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

The first time you run the application, it will download the embedding model (all-MiniLM-L6-v2) which is about 80MB.

## Usage

All PDF documents should be placed in the `PDF/` folder.

Run the application with your PDF document:

```bash
python main.py PDF/your_document.pdf
```

You can optionally specify which Ollama model to use:

```bash
python main.py PDF/document.pdf llama3
```

Example:
```bash
python main.py PDF/hr_policy.pdf
python main.py PDF/Twinkal.pdf llama2
```

The first run will process the PDF and create a vector database (saved in `./chroma_db`). Subsequent runs will load the existing database for faster startup.

### 🎉 Automatic PDF Switching

**The system now automatically detects when you switch PDFs!**

When you run the application with a different PDF, it will:
1. Automatically detect the change
2. Clear the old database
3. Process the new PDF

```bash
# First PDF
python3 main.py PDF/document1.pdf llama2
# ... ask questions ...

# Switch to different PDF - automatic detection!
python3 main.py PDF/document2.pdf llama2
# 🔄 Detected different PDF - clearing old database...
```

**No manual database clearing needed!** The system tracks which PDF you're using and rebuilds when necessary.

### Manual Database Clearing (Optional)

If you ever need to manually clear the database:

```bash
# Option 1: Use the helper script
python3 clear_db.py

# Option 2: Manually delete the folder
rm -rf chroma_db
```

### Example Questions

For an HR policy document:
- "What is the vacation policy?"
- "How many sick days do employees get?"
- "What is the remote work policy?"
- "Tell me about parental leave"
- "What are the working hours?"

For other documents, ask questions relevant to your content!

Type `quit` or `exit` to end the session.

## Project Structure

```
.
├── main.py             # Main application and CLI
├── pdf_processor.py    # PDF loading and text chunking
├── vector_store.py     # Vector database and local embeddings
├── hr_agent.py         # QA agent with Ollama (PDFAgent class)
├── suppress_telemetry.py  # Telemetry error suppression
├── clear_db.py         # Database clearing helper
├── requirements.txt    # Python dependencies
├── PDF/                # PDF documents folder
│   ├── hr_policy.pdf
│   ├── Twinkal.pdf
│   └── house_qna.pdf
└── README.md          # This file
```

## How It Works

1. **PDF Processing**: Extracts text from the PDF document and splits it into manageable chunks
2. **Embedding**: Creates vector embeddings of the text chunks using a local HuggingFace model (all-MiniLM-L6-v2)
3. **Vector Storage**: Stores embeddings in ChromaDB for fast similarity search
4. **Query Processing**: When you ask a question:
   - Your question is converted to an embedding
   - Relevant chunks are retrieved using similarity search
   - Ollama LLM generates an answer based on the retrieved context
5. **Response**: Displays the answer along with source page numbers

## Configuration

You can modify parameters in the code:

- **Chunk size**: Change `chunk_size` in `main.py` (default: 1000 characters)
- **Number of retrieved chunks**: Change `k` in `vector_store.get_retriever()` (default: 4)
- **Ollama model**: Pass as second argument or change default in `main.py`
  - llama2 (default, good balance)
  - llama3 (better quality)
  - mistral (fast)
  - phi3 (lightweight)
- **Embedding model**: Change `model_name` in `VectorStore()` initialization

## Troubleshooting

**Error: Connection refused to Ollama**
- Make sure Ollama is running: `ollama serve`
- Verify the model is installed: `ollama list`

**Error: PDF file not found**
- Check the path to your PDF file
- Use absolute path if relative path doesn't work

**Poor answer quality**
- Try using a more capable model like "llama3" or "mistral"
- Increase the number of retrieved chunks (k parameter)
- Adjust chunk size and overlap in PDFProcessor

**Slow performance**
- Use a smaller model like "phi3"
- Reduce the number of retrieved chunks
- Ensure Ollama has enough system resources

## Cost Considerations

- 100% FREE! No API costs
- All processing happens locally on your machine
- One-time download of embedding model (~80MB)
- Ollama models vary in size (2GB - 8GB depending on model)

## License

MIT
