import anthropic
import psycopg
from sentence_transformers import SentenceTransformer

from app.claims import ExtractedClaim
from app.retrieval import EMBEDDING_MODEL, search_articles
from app.review_store import ReviewItem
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


    