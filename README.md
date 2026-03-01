# Hybrid Search RAG Application

This project implements a Retrieval-Augmented Generation (RAG) system using **Hybrid Search** (combining sparse and dense retrieval) to improve answer quality.

## Features

- **Hybrid Retrieval**: Combines **BM25** (Keyword Search) and **Qdrant** (Vector Search) with weighted fusion.
- **Smart Chunking**: Uses `RecursiveCharacterTextSplitter` with structure-aware separators to respect document boundaries.
- **Score Normalization**: Normalizes scores from different retrieval methods for fair combination.
- **LLM Integration**: Uses **Groq** (Llama 3.3 70B) for fast and high-quality generation.
- **Professional Output**: Uses `rich` for beautiful terminal output.

## Prerequisites

- [Python 3.10+](https://www.python.org/downloads/)
- [Groq API Key](https://console.groq.com/keys)
- [HuggingFace Token](https://huggingface.co/settings/tokens) (Optional but recommended)

## Installation

1.  Clone the repository or navigate to the project directory.
2.  Install the required dependencies:

    ```bash
    pip install -r requirements.txt
    ```

## Configuration

1.  Create a `.env` file in the root directory.
2.  Add your API keys:

    ```env
    GROQ_API_KEY=your_groq_api_key_here
    HF_TOKEN=your_huggingface_token_here
    ```

## Usage

1.  Place your PDF file (e.g., `Hybrid Search Research Paper.pdf`) in the project directory.
2.  Run the application:

    ```bash
    python main.py
    ```

## Project Structure

-   `main.py`: Main application logic (Ingestion, Indexing, Retrieval, Generation).
-   `requirements.txt`: List of Python dependencies.
-   `.env`: Configuration file for API keys.
