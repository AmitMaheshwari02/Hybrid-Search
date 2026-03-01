import os
import logging
import numpy as np
from dotenv import load_dotenv
from typing import List, Tuple, Dict, Any, Optional
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_community.retrievers import BM25Retriever
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Initialize Rich Console
console = Console()

# Load environment variables
load_dotenv()

# Constants
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.3-70b-versatile"
PDF_PATH = "Hybrid Search Research Paper.pdf"

class HybridRetriever(BaseRetriever):
    """
    Custom Hybrid Retriever that combines BM25 (Sparse) and Vector Search (Dense)
    with Score Normalization and Weighted Fusion.
    """
    vector_store: QdrantVectorStore
    bm25_retriever: BM25Retriever
    k: int = 5
    alpha: float = 0.5  # Weight for Vector Search (1-alpha for BM25)

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun = None
    ) -> List[Document]:
        """
        Retrieve documents using both sparse and dense methods, normalize scores,
        and combine them using weighted fusion.
        """
        # 1. Fetch more candidates for re-ranking
        k_candidates = self.k * 2
        self.bm25_retriever.k = k_candidates

        # 2. Vector Search (Dense)
        try:
            vector_docs_and_scores = self.vector_store.similarity_search_with_score(query, k=k_candidates)
        except Exception as e:
            logger.error(f"Error during vector search: {e}")
            vector_docs_and_scores = []

        # 3. BM25 Search (Sparse)
        # We need raw scores for normalization, so we access the underlying vectorizer
        processed_query = self.bm25_retriever.preprocess_func(query)
        bm25_scores = self.bm25_retriever.vectorizer.get_scores(processed_query)
        
        # Get top indices for BM25
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:k_candidates]
        
        # 4. Helper for Min-Max Normalization
        def normalize(scores: List[float]) -> List[float]:
            if not scores:
                return []
            min_s, max_s = min(scores), max(scores)
            if max_s == min_s:
                return [1.0 for _ in scores]
            return [(s - min_s) / (max_s - min_s) for s in scores]

        # 5. Process and Normalize Scores
        all_docs_map: Dict[str, Document] = {}
        
        # Collect Vector Results
        vec_results: List[Tuple[str, float]] = []
        for doc, score in vector_docs_and_scores:
            all_docs_map[doc.page_content] = doc
            vec_results.append((doc.page_content, score))
            
        # Collect BM25 Results
        bm25_results: List[Tuple[str, float]] = []
        for idx in bm25_top_indices:
            # Note: doc preservation relies on index matching original splits
            doc = self.bm25_retriever.docs[idx] 
            score = bm25_scores[idx]
            all_docs_map[doc.page_content] = doc
            bm25_results.append((doc.page_content, score))
            
        # Normalize
        vec_scores_norm = normalize([s for _, s in vec_results])
        bm25_scores_norm = normalize([s for _, s in bm25_results])
        
        vec_score_map = {content: score for (content, _), score in zip(vec_results, vec_scores_norm)}
        bm25_score_map = {content: score for (content, _), score in zip(bm25_results, bm25_scores_norm)}
        
        # 6. Weighted Fusion
        final_scores: List[Tuple[Document, float]] = []
        for content, doc in all_docs_map.items():
            v_score = vec_score_map.get(content, 0.0)
            b_score = bm25_score_map.get(content, 0.0)
            
            final_score = (self.alpha * v_score) + ((1 - self.alpha) * b_score)
            final_scores.append((doc, final_score))
            
        # 7. Sort and Return Top K
        final_scores.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in final_scores[:self.k]]

def validate_env():
    """Validates environment variables."""
    if not os.getenv("GROQ_API_KEY"):
        console.print("[bold red]Error:[/bold red] GROQ_API_KEY not found in .env")
        raise ValueError("GROQ_API_KEY missing")
    if not os.getenv("HF_TOKEN"):
        console.print("[yellow]Warning:[/yellow] HF_TOKEN not found. HuggingFace might rate limit.")

def load_and_process_pdf(file_path: str) -> List[Document]:
    """Loads PDF and splits it into semantic chunks."""
    logger.info(f"Loading PDF from {file_path}...")
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    logger.info(f"Loaded {len(docs)} pages.")

    logger.info("Splitting documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
        is_separator_regex=False,
    )
    splits = text_splitter.split_documents(docs)
    logger.info(f"Created {len(splits)} chunks.")
    return splits

def setup_pipeline(splits: List[Document]) -> HybridRetriever:
    """Sets up the Vector Store, BM25, and Hybrid Retriever."""
    logger.info("Initializing Embeddings and Vector Store...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    
    # In-memory Vector Store
    vector_store = QdrantVectorStore.from_documents(
        splits,
        embeddings,
        location=":memory:", 
        collection_name="hybrid_search_collection",
    )
    
    logger.info("Setting up Hybrid Retriever...")
    bm25_retriever = BM25Retriever.from_documents(splits)
    
    hybrid_retriever = HybridRetriever(
        vector_store=vector_store,
        bm25_retriever=bm25_retriever,
        k=5,
        alpha=0.5
    )
    return hybrid_retriever

def generate_answer(retriever: HybridRetriever, query: str) -> str:
    """Generates an answer using the RAG pipeline."""
    logger.info(f"Querying LLM: {query}")
    
    llm = ChatGroq(model_name=LLM_MODEL, temperature=0)
    
    template = """You are a helpful AI assistant. Answer the question based ONLY on the following context.
    If the answer is not in the context, say so.
    
    Context:
    {context}
    
    Question: {question}
    """
    
    prompt = ChatPromptTemplate.from_template(template)
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    try:
        return rag_chain.invoke(query)
    except Exception as e:
        logger.error(f"Error during generation: {e}")
        return "Sorry, I encountered an error while processing your request."

def main():
    """Main execution function."""
    console.rule("[bold blue]Hybrid Search RAG Pipeline[/bold blue]")
    
    try:
        validate_env()
        
        if not os.path.exists(PDF_PATH):
            console.print(f"[bold red]Error:[/bold red] File {PDF_PATH} not found.")
            return

        with console.status("[bold green]Processing Document...[/bold green]", spinner="dots"):
            splits = load_and_process_pdf(PDF_PATH)
            hybrid_retriever = setup_pipeline(splits)

        query = 'What is "keyword-in-context" search, and how does it differ from a standard keyword search?'
        
        console.print(f"\n[bold cyan]Question:[/bold cyan] {query}\n")
        
        with console.status("[bold purple]Generating Answer...[/bold purple]", spinner="earth"):
            result = generate_answer(hybrid_retriever, query)
        
        console.print(Panel(Markdown(result), title="[bold green]Generated Answer[/bold green]", expand=False))
        
    except Exception as e:
        logger.exception("An unexpected error occurred")
        console.print(f"[bold red]Critical Error:[/bold red] {e}")

if __name__ == "__main__":
    main()

