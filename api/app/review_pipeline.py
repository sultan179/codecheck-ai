import anthropic
import psycopg
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from app.claims import ExtractedClaim, extract_claims, keep_grounded_claims
from app.llm import LLM_MODEL
from app.retrieval import EMBEDDING_MODEL, search_articles
from app.review_store import ReviewItem, save_review
from app.verdicts import citation_is_valid, judge_claim

TOP_K=3


def review_claim(client:anthropic.Anthropic, connection:psycopg.Connection, embedder: SentenceTransformer, claim:ExtractedClaim)-> tuple[ReviewItem, float]:
    articles=search_articles(connection, embedder.encode(claim.statement), EMBEDDING_MODEL, TOP_K)
    verdict,cost=judge_claim(client, claim, articles)
    model_verdict=verdict.verdict
    citation_ok=citation_is_valid(verdict,articles)
    if not citation_ok:
        verdict=verdict.model_copy(update={"verdict":"needs_review"})

    retrieved_ids=[]

    for article in articles:
        retrieved_ids.append(article.article_id)
    item=ReviewItem(claim=claim, retrieved_article_ids=retrieved_ids, model_verdict=model_verdict,
                    final_verdict=verdict, citation_check_passed=citation_ok)
    return item, cost


class ReviewReport(BaseModel):
    # One finished review: returned to script 07 now, sent to the API and the UI next.
    review_id: int
    total_cost_usd: float
    items: list[ReviewItem]


def review_document(client: anthropic.Anthropic, connection: psycopg.Connection,
                    embedder: SentenceTransformer, document_name: str,
                    document_text: str) -> ReviewReport:
    claim_list, total_cost = extract_claims(client, document_text)
    claims = keep_grounded_claims(claim_list.claims, document_text)
    items = []
    for claim in claims:
        item, cost = review_claim(client, connection, embedder, claim)
        total_cost += cost
        items.append(item)
    # Saved once at the end in one transaction: the total cost is known, and no half-reports are left behind.
    review_id = save_review(connection, document_name, document_text, LLM_MODEL,
                            EMBEDDING_MODEL, total_cost, items)
    return ReviewReport(review_id=review_id, total_cost_usd=total_cost, items=items)