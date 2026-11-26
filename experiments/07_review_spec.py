import anthropic
from sentence_transformers import SentenceTransformer

from app.claims import extract_claims, keep_grounded_claims
from app.config import Settings
from app.database import open_connection
from app.retrieval import EMBEDDING_MODEL
from app.review_pipeline import review_claim
from app.review_store import save_review
from app.llm import LLM_MODEL


SPEC_NAME = "spec_001"
SPEC_PATH = "data/specs/spec_001.md"


settings = Settings()
client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
with open(SPEC_PATH) as spec_file:
    spec_text = spec_file.read()

claim_list, total_cost = extract_claims(client, spec_text)
claims = keep_grounded_claims(claim_list.claims, spec_text)
downgraded = 0
items = []
with open_connection(settings) as connection:
    for claim in claims:
        item, cost = review_claim(client, connection, embedder, claim)
        total_cost += cost
        if not item.citation_check_passed:
            downgraded += 1
        items.append(item)
        verdict = item.final_verdict
        print(f"{verdict.verdict:15} | {verdict.cited_article_id:9} | {claim.statement}")
    review_id = save_review(connection, SPEC_NAME, spec_text, LLM_MODEL, EMBEDDING_MODEL, total_cost, items)

print(f"saved review {review_id} | {len(claims)} claims | downgraded: {downgraded} | cost ${total_cost:.5f}")