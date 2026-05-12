"""Central config — load .env once and expose constants."""
import os
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
CSV_PATH = os.getenv("CSV_PATH", "synthetic_it_support_tickets.csv")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "support_tickets")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
TOP_K = int(os.getenv("TOP_K", "5"))
# Cap how many tickets we embed on build. 0 = use the whole CSV.
SAMPLE_SIZE = int(os.getenv("SAMPLE_SIZE", "0"))
