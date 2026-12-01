"""
Rubric scorer: for each criterion, retrieves relevant evidence and scores 1-5.

Hard rule: NO score without proof. A criterion whose required inputs are missing
is "not scored" (score=None) and left out of the overall average. Every score
carries citations to evidence that was actually retrieved.
Each criterion has its OWN guidance — a missing feature affects Implementation Quality,
not Problem Understanding.
"""
import logging
import re

from app.core.models import RubricScore, ClaimValidation, UnifiedSubmission
from app.core import config
from app.storage import EvidenceStore
from app.llm import llm_json

logger = logging.getLogger(__name__)



CRITERION_SOURCE_WEIGHTS = {
    "Problem Understanding": ["deck", "video"],
    "Technical Approach": ["deck", "code"],
    "Implementation Quality": ["code", "url"],
    "Innovation / Originality": ["deck", "code"],
    "Communication & Demo Clarity": ["deck", "video"],
}

# At least one of these sources must exist, and be cited, for a criterion to be
# scored. e.g. a deck alone can never earn an Implementation Quality score.
CRITERION_REQUIRED_SOURCES = {
    "Problem Understanding": ["deck", "video"],
    "Technical Approach": ["code"],
    "Implementation Quality": ["code", "url"],
    "Innovation / Originality": ["deck", "code"],
    "Communication & Demo Clarity": ["deck", "video"],
}

SOURCE_NAMES = {
    "deck": "pitch deck",
    "video": "demo transcript",
    "code": "code repository",
    "url": "live prototype",
}

CRITERION_QUERIES = {
    "Problem Understanding": "problem statement user need pain point motivation",
    "Technical Approach": "architecture design decisions system approach tech stack",
    "Implementation Quality": "code structure error handling tests implementation details",
    "Innovation / Originality": "novel approach unique idea differentiator creative solution",
    "Communication & Demo Clarity": "explanation demo narrative walkthrough clarity presentation",
}


CRITERION_GUIDANCE = {
    "Problem Understanding": (
        "Score whether the problem is clearly defined, real, and well-motivated. "
        "DO NOT penalize for missing implementation — that belongs in Implementation Quality. "
        "If the deck clearly articulates a real user problem, score 4+. "
        "Score 1-2 ONLY if the problem is unclear, trivial, or absent."
    ),
    "Technical Approach": (
        "Score the soundness and appropriateness of the architectural approach. "
        "Consider whether the design makes sense for the problem. "
        "Penalize if the claimed architecture is fundamentally flawed or absent in code. "
        "Tech stack claims marked 'unverifiable' should NOT lower this score — they are neutral."
    ),
    "Implementation Quality": (
        "Score what actually exists in code and the prototype. "
        "Contradicted feature claims (claimed but not implemented) ARE a real signal here. "
        "Working prototype features = positive evidence. "
        "Missing core features = score 1-2. Working basic features in an MVP = score 3+."
    ),
    "Innovation / Originality": (
        "Score whether the approach is novel or creative. "
        "Don't conflate execution quality with innovation. "
        "A simple but novel idea can score well; a complex but generic implementation should score modestly. "
        "Reuse of standard tools (RAG, sentiment analysis) without a twist = score 2-3."
    ),
    "Communication & Demo Clarity": (
        "Score how clearly the deck and demo explain the project. "
        "DO NOT penalize for missing features — that's Implementation Quality's job. "
        "A clear demo of a small feature set is better than a vague demo of many. "
        "Hedging in the demo ('coming soon', 'roadmap') for many features = score 2-3."
    ),
}


SCORING_SYSTEM = """You score a submission on ONE rubric criterion using retrieved evidence.

Scoring scale (1-5):
1 = Absent or deeply flawed — work is essentially missing
2 = Below expectations — significant gaps, multiple contradicted core claims
3 = Adequate / meets basics — most claims supported; some gaps acceptable for an MVP
4 = Strong / above average — claims well-backed with minor gaps
5 = Exceptional — comprehensive evidence across multiple sources

CRITICAL RULES:
- Base your score ONLY on the provided evidence. No outside assumptions.
- Cite specific source_ids (e.g. "slide_3", "src/auth.py", "video_02:10", "url_test_note_creation").
- Each criterion is INDEPENDENT — read the criterion-specific guidance carefully.
- Do NOT conflate criteria. A broken prototype affects Implementation Quality, NOT Problem Understanding.
- Reserve score=1 for genuinely absent work, not "could be better".
- NEVER treat UI quality claims ("clean", "simple", "intuitive") as positive evidence. They are subjective and unverifiable.

Claim status meanings:
- "verified": confirmed across multiple sources, including ground truth (URL/code) — POSITIVE signal
- "partial": one supporting source only — MILD positive
- "unverifiable": tech stack / subjective — NEUTRAL, ignore
- "planned": explicitly future feature — NEUTRAL, do not penalize as missing
- "contradicted": claim does not match reality — REAL negative signal
- "unsupported": claimed only in deck, no backing — mild negative

Return JSON:
{
  "score": 1-5,
  "reasoning": "2-3 sentences grounded in the evidence, referencing claim statuses where relevant",
  "citations": ["source_id1", "source_id2", ...],
  "confidence": 0.0-1.0
}
"""


def _not_scored(criterion: str, reason: str) -> RubricScore:
    return RubricScore(
        criterion=criterion, score=None,
        reasoning=f"Not scored: {reason} It is not counted in the overall score.",
        citations=[], confidence=0.0,
    )


def _match_citations(raw, source_of: dict) -> list[str]:
    """
    Map the model's citations onto IDs of evidence it was actually shown.
    Models decorate IDs ("【video_00:05】", "video_00:05 (video)", or just the
    timestamp "00:05"), so match the ID inside the text; invented IDs match nothing.
    """
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    found = []
    for item in raw:
        # gpt-oss likes typographic hyphens
        text = re.sub("[\u2010-\u2013]", "-", str(item))
        for sid in source_of:
            if not sid:
                continue
            names = [sid]
            if re.fullmatch(r"video_\d[\d:]+", sid):
                names.append(sid[len("video_"):])
            if any(re.search(rf"(?<![\w/.:-]){re.escape(n)}(?![\w/:-]|\.\w)", text)
                   for n in names) and sid not in found:
                found.append(sid)
    return found


def _missing_reason(required: list[str], provided: set[str]) -> str:
    parts = []
    for source in required:
        name = SOURCE_NAMES[source]
        if source not in provided:
            parts.append(f"the {name} was not provided")
        else:
            parts.append(f"the {name} was provided but gave no usable evidence")
    text = " and ".join(parts)
    return text[0].upper() + text[1:] + "."


def _score_one_criterion(
    criterion: str,
    store: EvidenceStore,
    unified: UnifiedSubmission,
    validations: list[ClaimValidation],
    provided: set[str],
) -> RubricScore:
    query = CRITERION_QUERIES.get(criterion, criterion)
    allowed = CRITERION_SOURCE_WEIGHTS[criterion]
    required = CRITERION_REQUIRED_SOURCES[criterion]

    available = store.count_by_source()
    if not any(available.get(s) for s in required):
        return _not_scored(criterion, _missing_reason(required, provided))

    # Retrieve per source, so one source cannot crowd out another. Sources that
    # are not valid proof for this criterion are never shown to the model.
    evidence_items = []
    seen = set()
    for source in allowed:
        if not available.get(source):
            continue
        for r in store.query(query, k=6, source_types=[source]):
            key = r["metadata"].get("source_id", "") + r["text"][:60]
            if key not in seen:
                seen.add(key)
                evidence_items.append(r)

    if not evidence_items:
        return _not_scored(criterion, "no evidence could be retrieved for it.")

    SUBJECTIVE_NOISE = [
        "clean", "simple ui", "beautiful", "intuitive", "user-friendly",
        "modern", "elegant", "minimal", "seamless", "smooth", "polished",
    ]

    def _is_subjective_noise(text: str, source_type: str) -> bool:
        if source_type != "deck":
            return False
        t = text.lower()
        noise_hits = sum(1 for kw in SUBJECTIVE_NOISE if kw in t)
        return noise_hits >= 2 and len(t) < 200

    filtered_evidence = [
        r for r in evidence_items
        if not _is_subjective_noise(r["text"], r["metadata"].get("source_type", ""))
    ]
    if not filtered_evidence:
        filtered_evidence = evidence_items  # fallback if everything got filtered

    evidence_text = "\n\n".join(
        f"[{r['metadata'].get('source_id', '?')}] ({r['metadata'].get('source_type', '')})\n"
        f"{r['text'][:400]}"
        for r in filtered_evidence
    )

    # Count all claim statuses including the new categories
    verified_count = sum(1 for v in validations if v.status == "verified")
    partial_count = sum(1 for v in validations if v.status == "partial")
    contradicted_count = sum(1 for v in validations if v.status == "contradicted")
    unsupported_count = sum(1 for v in validations if v.status == "unsupported")
    unverifiable_count = sum(1 for v in validations if v.status == "unverifiable")
    planned_count = sum(1 for v in validations if v.status == "planned")

    # Get the criterion-specific guidance — this is the key fix
    guidance = CRITERION_GUIDANCE.get(
        criterion,
        "Score using your best judgment based on the evidence.",
    )

    context = f"""CRITERION: {criterion}

CRITERION-SPECIFIC GUIDANCE (READ CAREFULLY):
{guidance}

SUBMISSION CONTEXT:
Problem: {unified.problem}
Solution: {unified.solution}
Tech stack: {', '.join(unified.tech_stack) if unified.tech_stack else 'unclear'}

CLAIM VALIDATION SUMMARY:
- Verified (multi-source confirmation, including URL/code): {verified_count}     [POSITIVE]
- Partial (one supporting source only): {partial_count}                          [mild positive]
- Unverifiable (tech stack / subjective claims): {unverifiable_count}            [NEUTRAL — ignore]
- Planned (explicitly future features): {planned_count}                          [NEUTRAL — do not penalize]
- Contradicted (claim does not match prototype/code): {contradicted_count}       [REAL NEGATIVE]
- Unsupported (claimed only in deck, no backing): {unsupported_count}            [mild negative]

REMINDERS:
- This is the {criterion} criterion specifically. Apply the guidance above.
- An MVP with clear problem framing + 1-2 working features = score 3+, not 1.
- "Unverifiable" and "Planned" are NEUTRAL signals — do not let them pull the score down.
- Only "Contradicted" claims represent a true promise-vs-reality gap.
- Judge only what was provided. Never lower the score because an input is missing.
- Cite at least one source_id of type: {', '.join(required)}.

RETRIEVED EVIDENCE:
{evidence_text}

Score this criterion fairly per the guidance above."""

    # Only citations that point at evidence the model was actually shown count
    source_of = {r["metadata"].get("source_id", ""): r["metadata"].get("source_type", "")
                 for r in filtered_evidence}
    valid_ids = ", ".join(sid for sid, st in source_of.items() if st in required)
    context += ("\n\nIn \"citations\", copy source_id values exactly. "
                f"Include at least one of: {valid_ids}")

    # One retry: a model that forgets to cite usually does so when reminded
    for attempt in range(2):
        result = llm_json(SCORING_SYSTEM, context, judge=True)
        if not isinstance(result, dict):
            result = {}
        citations = _match_citations(result.get("citations"), source_of)
        has_proof = any(source_of[c] in required for c in citations)
        if has_proof and "score" in result:
            break
        logger.warning("%s: unusable reply (attempt %d), citations=%r",
                       criterion, attempt + 1, result.get("citations"))
        context += "\n\nYour previous reply lacked a valid score or citation."

    try:
        score = max(1, min(5, int(result["score"])))
    except (KeyError, ValueError, TypeError):
        return _not_scored(criterion, "the model returned no valid score.")
    if not has_proof:
        names = " or ".join(SOURCE_NAMES[s] for s in required)
        return _not_scored(criterion, f"the model cited no proof from the {names}.")

    try:
        confidence = float(result.get("confidence", 0.7))
    except (ValueError, TypeError):
        confidence = 0.7

    return RubricScore(
        criterion=criterion,
        score=score,
        reasoning=result.get("reasoning", "No reasoning provided."),
        citations=citations,
        confidence=confidence,
    )


def score_rubric(
    store: EvidenceStore,
    unified: UnifiedSubmission,
    validations: list[ClaimValidation],
    provided: set[str],
) -> list[RubricScore]:
    """Score all rubric criteria. `provided` names the inputs the user supplied."""
    scores = []
    for criterion in config.RUBRIC_CRITERIA:
        try:
            scores.append(_score_one_criterion(
                criterion, store, unified, validations, provided))
        except Exception as e:
            logger.error("Scoring failed for %s: %s", criterion, e)
            scores.append(_not_scored(criterion, f"scoring failed ({e})."))
    return scores
