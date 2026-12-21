"""Central configuration: model names, RAG parameters and storage paths."""
from dotenv import load_dotenv

load_dotenv()

LLM_MODEL = "gemini-2.5-flash"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# RAG parameters
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETRIEVER_K = 4

# Storage (the whole data/ folder is gitignored)
DATA_DIR = "data"
DB_PATH = f"{DATA_DIR}/chatbot.db"
VECTORSTORE_DIR = f"{DATA_DIR}/vectorstores"
