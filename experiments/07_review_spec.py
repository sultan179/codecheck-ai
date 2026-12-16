import anthropic
from sentence_transformers import SentenceTransformer

from app.config import Settings
from app.database import open_connection
from app.retrieval import EMBEDDING_MODEL
from app.review_pipeline import review_document


SPEC_NAME = "spec_001"
SPEC_PATH = "data/specs/spec_001.md"


settings = Settings()
client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
with open(SPEC_PATH) as spec_file:
    spec_text = spec_file.read()

with open_connection(settings) as connection:
    report = review_document(client, connection, embedder, SPEC_NAME, spec_text)

downgraded = 0
for item in report.items:
    if not item.citation_check_passed:
        downgraded += 1
    verdict = item.final_verdict
    print(f"{verdict.verdict:15} | {verdict.cited_article_id:9} | {item.claim.statement}")

print(f"saved review {report.review_id} | {len(report.items)} claims | downgraded: {downgraded} | cost ${report.total_cost_usd:.5f}")