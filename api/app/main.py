import anthropic
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from sentence_transformers import SentenceTransformer

from app.config import Settings
from app.database import is_database_reachable, open_connection
from app.retrieval import EMBEDDING_MODEL
from app.review_pipeline import ReviewReport, review_document

app = FastAPI(title="CodeCheck AI")
settings = Settings()
# Created once when the server starts, not per request: the embedder takes seconds to load.
client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")


class ReviewRequest(BaseModel):
    # Trim spaces before the length checks, so "   " counts as empty.
    model_config = ConfigDict(str_strip_whitespace=True)
    document_name: str = Field(min_length=1, max_length=200)
    # Every claim costs money, so empty or very long input is rejected before any model call.
    document_text: str = Field(min_length=1, max_length=20000)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "db": is_database_reachable(settings)}


@app.post("/reviews", status_code=201)
def create_review(request: ReviewRequest) -> ReviewReport:
    # Plain def, not async def: the pipeline blocks for ~20-30 s, and FastAPI runs
    # plain-def endpoints in a worker thread, so the server stays responsive meanwhile.
    with open_connection(settings) as connection:
        return review_document(client, connection, embedder,
                               request.document_name, request.document_text)