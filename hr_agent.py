"""Question-answering agent for PDF documents."""
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


class PDFAgent:
    """Question-answering agent for PDF documents."""

    def __init__(self, model: str = "llama2", temperature: float = 0):
        """Initialize the QA agent with Ollama.

        Args:
            model: Ollama model to use (llama2, mistral, llama3, etc.)
            temperature: Sampling temperature (0 = deterministic)
        """
        self.llm = Ollama(
            model=model,
            temperature=temperature
        )
        self.qa_chain = None

    def setup_qa_chain(self, retriever) -> None:
        """Set up the question-answering chain.

        Args:
            retriever: Document retriever from vector store
        """
        # Custom prompt template for PDF questions
        prompt_template = """You are a document assistant. Answer the question using the context provided below from the PDF document.

IMPORTANT INSTRUCTIONS:
- Look carefully through ALL the context provided
- The answer might be in a summary section at the top of the document
- Extract specific numbers, dates, or amounts when present
- If you find the answer anywhere in the context, provide it clearly and directly
- Only say you don't have the information if it's truly not in ANY part of the context
- Do not make up information or use general knowledge

Context from Document:
{context}

Question: {question}

Answer (based strictly on the context above):"""

        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )

        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )

    def ask(self, question: str) -> dict:
        """Ask a question about the PDF document.

        Args:
            question: User's question

        Returns:
            Dictionary with 'answer' and 'source_documents'
        """
        if not self.qa_chain:
            raise ValueError("QA chain not set up. Call setup_qa_chain first.")

        result = self.qa_chain.invoke({"query": question})
        return {
            'answer': result['result'],
            'source_documents': result['source_documents']
        }
