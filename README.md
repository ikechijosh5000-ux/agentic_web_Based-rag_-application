# Agentic Web-Based RAG Knowledge Assistant

An agentic Retrieval-Augmented Generation (RAG) application that processes web content, creates searchable knowledge chunks, stores embeddings in ChromaDB, and generates evidence-based answers using CrewAI and Groq.

## Project Structure

```text
Agentic Web-Based RAG Knowledge Assistant/
│
├── Agentic_Web-Based_RAG.py       # Main application
├── .env                           # Environment variables and API keys
├── .gitignore                     # Git exclusion rules
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
│
├── data/
│   ├── raw/
│   │   └── website_raw.html       # Downloaded HTML content
│   │
│   └── processed/
│       └── website_content.md     # Cleaned Markdown content
│
├── chroma_db/                     # Persistent ChromaDB storage
│
├── logs/
│   └── rag_application.log        # Application execution logs
│
└── .venv/                         # Python virtual environment
```

## Key Technologies

- **Python 3.12+** – Core application development.
- **Requests** – HTTP requests and content downloading.
- **BeautifulSoup4** – HTML parsing and cleaning.
- **LangChain** – Document processing, splitting and retrieval.
- **Hugging Face** – Text embedding generation.
- **ChromaDB** – Persistent vector database.
- **CrewAI** – Agent orchestration and task execution.
- **Groq** – Large language model inference.

## Core Features

- Automated content extraction and cleaning.
- HTML-to-Markdown conversion.
- Markdown section splitting and recursive chunking.
- Document metadata and deterministic IDs.
- Hugging Face embedding generation.
- Persistent ChromaDB synchronization.
- Maximum Marginal Relevance (MMR) retrieval.
- Relevance-based question filtering.
- CrewAI-powered question answering.
- Citation ID validation.
- Interactive command-line interface.
- Application logging and error handling.

## Installation

**1. Clone the repository**

```bash
git clone <repository-url>
cd "Agentic Web-Based RAG Knowledge Assistant"
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

**3. Activate the environment**

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

## Environment Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Keep your API key private. Never commit your `.env` file to GitHub.

## Run the Application

```bash
python Agentic_Web-Based_RAG.py
```

The application initializes the embedding model, ChromaDB, document processing pipeline, retriever, Groq LLM, and CrewAI agent before starting the interactive assistant.

## Application Workflow

```text
Content Acquisition
       ↓
HTML Cleaning
       ↓
Markdown Conversion
       ↓
Section Splitting
       ↓
Document Chunking
       ↓
Metadata & Document IDs
       ↓
Hugging Face Embeddings
       ↓
ChromaDB Synchronization
       ↓
MMR Retrieval
       ↓
Context Construction
       ↓
CrewAI Agent + Groq LLM
       ↓
Citation Validation
       ↓
Evidence-Based Answers
```

## Usage

Enter a question when prompted:

```text
You: What is machine learning?
```

To close the application:

```text
You: exit
```

Other supported exit commands:

```text
quit
q
```

## Important Notes

- Python 3.12 or later is recommended.
- A valid Groq API key is required.
- The embedding model is downloaded and loaded through Hugging Face.
- ChromaDB maintains persistent vector storage.
- The assistant answers using retrieved indexed content rather than performing live web searches during question answering.
- Keep `.env`, `.venv`, logs, and generated database files out of version control where appropriate.

## License

Specify your preferred open-source license before distributing this project.