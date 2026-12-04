import json
from typing import Literal
from pydantic import BaseModel
import anthropic
from sentence_transformers import SentenceTransformer
from app.claims import ExtractedClaim
from app.config import Settings
from app.database import open_connection
from app.retrieval import EMBEDDING_MODEL
from app.review_pipeline import review_claim
from app.review_store import ReviewItem

CASES_PATH = "data/eval/verdict_cases.json"
RUNS = 3


class LabeledCase(BaseModel):
    case_id: str
    scenario: str
    origin: str
    claim_statement: str
    spec_sentence: str
    source_document: str
    edition: str
    required_articles: list[str]
    applicability: str
    expected_verdict: Literal["potential_issue", "no_issue_found", "needs_review"]
    label_confidence: Literal["definitive", "uncertain"]
    rationale: str


def load_cases(path: str) -> list[LabeledCase]:
    # Validate every label on load, so a typo is caught
    # instead of silently counting as a wrong answer.
    with open(path) as cases_file:
        raw_cases = json.load(cases_file)
    cases = []
    for raw_case in raw_cases:
        cases.append(LabeledCase.model_validate(raw_case))
    return cases
class CaseResult(BaseModel):
    case: LabeledCase
    item: ReviewItem


def run_all_cases(client: anthropic.Anthropic, connection, embedder: SentenceTransformer,
                  cases: list[LabeledCase]) -> tuple[list[CaseResult], float]:
    # The labelled claim goes straight in, skipping extraction,
    # so this scores the verdict stage alone.
    results = []
    total_cost = 0.0
    for case in cases:
        claim = ExtractedClaim(statement=case.claim_statement, source_quote=case.spec_sentence)
        item, cost = review_claim(client, connection, embedder, claim)
        total_cost += cost
        results.append(CaseResult(case=case, item=item))
    return results, total_cost

class RunScore(BaseModel):
    definitive_cases: int = 0
    correct: int = 0
    real_issues: int = 0
    false_passes: int = 0
    abstentions: int = 0
    appropriate_abstentions: int = 0
    definitive_answers: int = 0
    correct_citations: int = 0


def citation_matches_label(result: CaseResult) -> bool:
    cited_id = result.item.final_verdict.cited_article_id.rstrip(".")
    return cited_id in result.case.required_articles


def score_run(results: list[CaseResult]) -> RunScore:
    # Uncertain labels are skipped: we can't mark an answer wrong
    # when we aren't sure of the right answer ourselves.
    score = RunScore()
    for result in results:
        if result.case.label_confidence != "definitive":
            continue
        expected = result.case.expected_verdict
        got = result.item.final_verdict.verdict
        score.definitive_cases += 1
        if got == expected:
            score.correct += 1
        if expected == "potential_issue":
            score.real_issues += 1
            if got == "no_issue_found":
                score.false_passes += 1
        if got == "needs_review":
            score.abstentions += 1
            if expected == "needs_review":
                score.appropriate_abstentions += 1
        else:
            score.definitive_answers += 1
            if citation_matches_label(result):
                score.correct_citations += 1
    return score

def print_score(run_number: int, score: RunScore, cost: float) -> None:
    print(f"run {run_number}: correct {score.correct}/{score.definitive_cases}"
          f" | false passes {score.false_passes}/{score.real_issues}"
          f" | abstained {score.abstentions} (appropriate {score.appropriate_abstentions})"
          f" | citations {score.correct_citations}/{score.definitive_answers}"
          f" | ${cost:.5f}")


def count_scenarios(cases: list[LabeledCase]) -> int:
    scenarios = set()
    for case in cases:
        if case.label_confidence == "definitive":
            scenarios.add(case.scenario)
    return len(scenarios)

settings = Settings()
client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
cases = load_cases(CASES_PATH)
print(f"{len(cases)} cases, {count_scenarios(cases)} unique scenarios (definitive)")
with open_connection(settings) as connection:
    for run_number in range(1, RUNS + 1):
        results, cost = run_all_cases(client, connection, embedder, cases)
        print_score(run_number, score_run(results), cost)
        for result in results:
            expected = result.case.expected_verdict
            got = result.item.final_verdict.verdict
            if got != expected:
                print(f"   miss {result.case.case_id}: expected {expected}, got {got}")