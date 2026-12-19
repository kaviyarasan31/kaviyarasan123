"""KAVIYARASAN PERSONAL OFFLINE AI: local TF-IDF retrieval model with deterministic identity-intent resolution.

No pretrained LLM, no Qwen, and no external paid AI APIs are used.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

ABSTAIN = "I don't have that information in my personal knowledge base yet."
ASSISTANT_IDENTITY_RESPONSE = (
    "I am KAVIYARASAN PERSONAL OFFLINE AI, a personal knowledge assistant built around "
    "Kaviyarasan M.'s verified profile, education, projects and skills."
)
DEFAULT_THRESHOLD = 0.28

_CONTRACTIONS: dict[str, str] = {
    "what's": "what is",
    "who's": "who is",
    "where's": "where is",
    "when's": "when is",
    "how's": "how is",
    "why's": "why is",
    "you're": "you are",
    "i'm": "i am",
    "he's": "he is",
    "she's": "she is",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "what're": "what are",
    "who're": "who are",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "can't": "cannot",
    "won't": "will not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "i'd": "i would",
    "you'd": "you would",
    "i'll": "i will",
    "you'll": "you will",
}

_ASSISTANT_EXACT_PHRASES = {
    "what is your name",
    "tell me your name",
    "your name",
    "may i know your name",
    "who are you",
    "what are you",
    "who am i speaking with",
    "who am i talking to",
    "what should i call you",
    "how should i call you",
    "what is this ai called",
    "what is this assistant called",
    "what is the name of this ai",
    "are you kaviyarasan personal offline ai",
    "are you the kaviyarasan personal offline ai",
    "are you kaviyarasan personal ai",
    "introduce yourself",
    "tell me about yourself",
}

_QUERY_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "called", "can", "could",
    "did", "do", "does", "for", "from", "give", "has", "have", "he", "her",
    "him", "his", "how", "i", "in", "is", "it", "its", "kind", "me", "mention",
    "mentioned", "my", "named", "kaviyarasan", "of", "on", "one", "or", "please",
    "say", "she", "should", "tell", "that", "the", "their", "them", "they",
    "this", "to", "type", "was", "were", "what", "when", "where", "which",
    "who", "whom", "whose", "why", "will", "with", "would", "you", "your",
})

_OWNER_IDENTITY_PHRASES = {
    "who is kaviyarasan",
    "who is kaviyarasan m",
    "tell me about kaviyarasan",
    "tell me about kaviyarasan m",
    "whose personal assistant are you",
    "whose assistant are you",
    "who is your owner",
    "who do you represent",
    "who is this assistant for",
    "about kaviyarasan",
    "introduce kaviyarasan",
    "can you introduce kaviyarasan",
    "give me a short introduction to kaviyarasan",
    "what is my name",
    "who am i",
}


def normalize_text(text: str) -> str:
    """Normalize a question for deterministic intent matching and TF-IDF retrieval."""
    cleaned = (text or "").strip().lower()
    if not cleaned:
        return ""

    # Normalize smart apostrophes to ASCII.
    cleaned = cleaned.replace("\u2019", "'").replace("\u2018", "'")

    # Expand common contractions before stripping punctuation.
    for contraction, expansion in _CONTRACTIONS.items():
        cleaned = re.sub(rf"\b{re.escape(contraction)}\b", expansion, cleaned)

    # Strip possessive 's (e.g. "kaviyarasan's" -> "kaviyarasan").
    cleaned = re.sub(r"\b([a-z0-9]+)'s\b", r"\1", cleaned)

    # Normalize common domain abbreviations.
    cleaned = re.sub(r"\bdob\b", "date of birth", cleaned)
    cleaned = re.sub(r"\btenth\b", "10th", cleaned)
    cleaned = re.sub(r"\btwelfth\b", "12th", cleaned)

    # Remove remaining punctuation and collapse whitespace.
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # Lightweight domain lemmatization for singular/plural consistency.
    lemma_map = {
        "projects": "project",
        "skills": "skill",
        "technologies": "technology",
        "tools": "tool",
        "languages": "language",
        "roles": "role",
        "goals": "goal",
        "results": "result",
        "marks": "mark",
        "scores": "score",
        "certifications": "certification",
        "certificates": "certificate",
        "semesters": "semester",
        "knows": "know",
        "studies": "study",
        "studying": "study",
    }
    tokens = [lemma_map.get(tok, tok) for tok in cleaned.split()]
    return " ".join(tokens)


def load_records_safe(path: str | Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Load JSONL records while collecting warnings for any corrupted lines."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Knowledge base not found: {path}")

    records: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                warnings.append(f"Line {line_no}: invalid JSON ({exc})")
                continue

            if not isinstance(item, dict):
                warnings.append(f"Line {line_no}: JSON record must be an object")
                continue

            missing = [k for k in ("id", "category", "questions", "answer") if k not in item]
            if missing:
                warnings.append(f"Line {line_no}: missing required field(s): {', '.join(missing)}")
                continue

            if not isinstance(item["questions"], list) or not item["questions"]:
                warnings.append(f"Line {line_no}: questions must be a non-empty list")
                continue

            answer_text = str(item["answer"]).strip()
            if not answer_text:
                warnings.append(f"Line {line_no}: answer cannot be empty")
                continue

            if "[PLACEHOLDER" in answer_text:
                warnings.append(
                    f"Line {line_no} ({item['id']}): contains placeholder text"
                )
                continue

            record_id = str(item["id"])
            if record_id in seen_ids:
                warnings.append(f"Line {line_no}: duplicate record ID '{record_id}'")
                continue

            seen_ids.add(record_id)
            records.append(item)

    return records, warnings


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Load and strictly validate the personal knowledge JSONL dataset."""
    records, warnings = load_records_safe(path)
    if warnings:
        raise ValueError("Knowledge base validation failed:\n- " + "\n- ".join(warnings))
    if len(records) < 8:
        raise ValueError(f"Only {len(records)} real records found; at least 8 are required.")
    return records


def detect_duplicate_questions(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect normalized question phrasings that appear multiple times."""
    seen: dict[str, list[str]] = {}
    for record in records:
        rid = str(record["id"])
        for question in record["questions"]:
            norm = normalize_text(str(question))
            if not norm:
                continue
            seen.setdefault(norm, []).append(rid)

    duplicates: list[dict[str, Any]] = []
    for norm_q, record_ids in seen.items():
        if len(record_ids) > 1:
            duplicates.append({
                "normalized_question": norm_q,
                "record_ids": record_ids,
                "cross_record": len(set(record_ids)) > 1,
            })
    return duplicates


def _strip_stop_words(text: str) -> str:
    """Keep only content-bearing tokens for character n-gram matching."""
    tokens = [tok for tok in text.split() if tok not in _QUERY_STOP_WORDS]
    return " ".join(tokens)


def make_vectorizer() -> FeatureUnion:
    """Create a weighted word + character n-gram TF-IDF vectorizer over content tokens."""
    return FeatureUnion(
        transformer_list=[
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    stop_words=sorted(_QUERY_STOP_WORDS),
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                    token_pattern=r"(?u)\b\w+\b",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    lowercase=True,
                    strip_accents="unicode",
                    preprocessor=_strip_stop_words,
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    min_df=2,
                ),
            ),
        ],
        transformer_weights={"word": 0.80, "char": 0.20},
    )


def _examples(records: list[dict[str, Any]]) -> list[tuple[str, str]]:
    examples: list[tuple[str, str]] = []
    seen_per_record: set[tuple[str, str]] = set()
    for record in records:
        rid = str(record["id"])
        for question in record["questions"]:
            norm = normalize_text(str(question))
            if norm and (norm, rid) not in seen_per_record:
                seen_per_record.add((norm, rid))
                examples.append((norm, rid))
    return examples


def _record_scores(query_vector, question_matrix, example_record_ids) -> list[tuple[str, float]]:
    sims = cosine_similarity(query_vector, question_matrix).ravel()
    best_by_record: dict[str, float] = {}
    for record_id, score in zip(example_record_ids, sims):
        best_by_record[record_id] = max(best_by_record.get(record_id, 0.0), float(score))
    return sorted(best_by_record.items(), key=lambda item: item[1], reverse=True)


def _record_result(record: dict[str, Any], score: float, match_type: str) -> dict[str, Any]:
    return {
        "answer": str(record["answer"]),
        "matched": True,
        "score": float(score),
        "category": str(record["category"]),
        "record_id": str(record["id"]),
        "source": str(record.get("source", "personal_data.jsonl")),
        "match_type": match_type,
    }


def resolve_identity_intent(
    question: str, records: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Deterministically resolve assistant identity, owner identity, and core profile intents.

    Executes BEFORE TF-IDF retrieval so assistant identity is never confused with owner identity.
    """
    norm = normalize_text(question)
    if not norm:
        return None

    record_by_id = {str(r["id"]): r for r in records}

    # A0. Direct confusion check: "Are you Kaviyarasan?"
    if norm in {"are you kaviyarasan", "are you kaviyarasan m", "are you kaviyarasan himself", "is this kaviyarasan"}:
        return {
            "answer": f"No, {ASSISTANT_IDENTITY_RESPONSE[0].lower()}{ASSISTANT_IDENTITY_RESPONSE[1:]}",
            "matched": True,
            "score": 1.0,
            "category": "Assistant identity",
            "record_id": "intent-assistant-identity",
            "source": "Deterministic identity-intent resolver",
            "match_type": "intent_resolver",
        }

    # A. Assistant identity
    if norm in _ASSISTANT_EXACT_PHRASES or re.search(
        r"\b(what is your name|who are you|tell me your name|what should i call you|"
        r"what is this ai called|are you kaviyarasan personal(?: offline)? ai|tell me about yourself)\b",
        norm,
    ):
        return {
            "answer": ASSISTANT_IDENTITY_RESPONSE,
            "matched": True,
            "score": 1.0,
            "category": "Assistant identity",
            "record_id": "intent-assistant-identity",
            "source": "Deterministic identity-intent resolver",
            "match_type": "intent_resolver",
        }

    # B. Owner identity
    if norm in _OWNER_IDENTITY_PHRASES or re.search(
        r"\b(who is kaviyarasan|tell me about kaviyarasan|whose personal assistant are you|"
        r"whose assistant are you|who is your owner|what is my name|who am i)\b",
        norm,
    ):
        if "intro-001" in record_by_id:
            return _record_result(record_by_id["intro-001"], 1.0, "intent_resolver")

    # C. Profile-specific deterministic intents (education, technical skills, academic results)
    if re.search(r"\b(10th|12th|school|state board)\b", norm) and "school-results-001" in record_by_id:
        return _record_result(record_by_id["school-results-001"], 1.0, "intent_resolver")

    if re.search(r"\b(cgpa|semester|gpa|academic result|academic performance)\b", norm):
        if "academic-001" in record_by_id:
            return _record_result(record_by_id["academic-001"], 1.0, "intent_resolver")

    if re.search(r"\b(technical skill|his skill|kaviyarasan skill|my skill)\b", norm):
        if "skill-001" in record_by_id:
            return _record_result(record_by_id["skill-001"], 1.0, "intent_resolver")

    if re.search(r"\b(kaviyarasan education|his education|educational background|what degree|where does kaviyarasan study|my education)\b", norm):
        if "edu-001" in record_by_id:
            return _record_result(record_by_id["edu-001"], 1.0, "intent_resolver")

    return None


def train_model(
    dataset_path: str | Path = "dataset/personal_data.jsonl",
    model_path: str | Path = "models/niresh_personal_ai.joblib",
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Train the local TF-IDF retrieval model and save it with training metadata."""
    records = load_records(dataset_path)
    duplicates = detect_duplicate_questions(records)
    all_examples = _examples(records)

    # Hold out the last phrasing of each record for a simple paraphrase check.
    train_texts: list[str] = []
    train_ids: list[str] = []
    heldout: list[tuple[str, str]] = []
    for record in records:
        questions = []
        seen_q: set[str] = set()
        for q in record["questions"]:
            norm = normalize_text(str(q))
            if norm and norm not in seen_q:
                seen_q.add(norm)
                questions.append(norm)
        if len(questions) >= 2:
            train_texts.extend(questions[:-1])
            train_ids.extend([str(record["id"])] * (len(questions) - 1))
            heldout.append((questions[-1], str(record["id"])))
        else:
            train_texts.extend(questions)
            train_ids.extend([str(record["id"])] * len(questions))

    holdout_accuracy = None
    if heldout and train_texts:
        eval_vectorizer = make_vectorizer()
        eval_matrix = eval_vectorizer.fit_transform(train_texts)
        correct = 0
        for question, expected_id in heldout:
            qv = eval_vectorizer.transform([question])
            ranked = _record_scores(qv, eval_matrix, train_ids)
            if ranked and ranked[0][0] == expected_id and ranked[0][1] >= threshold:
                correct += 1
        holdout_accuracy = correct / len(heldout)

    # Final fit on all normalized verified question phrasings.
    vectorizer = make_vectorizer()
    question_texts = [q for q, _ in all_examples]
    example_record_ids = [rid for _, rid in all_examples]
    question_matrix = vectorizer.fit_transform(question_texts)

    payload = {
        "model_name": "KAVIYARASAN PERSONAL OFFLINE AI",
        "model_type": "TF-IDF text retrieval model",
        "uses_pretrained_llm": False,
        "uses_qwen": False,
        "description": (
            "A local TF-IDF text retrieval model with deterministic identity-intent "
            "resolution, fitted on Kaviyarasan M.'s verified JSONL records. It returns stored "
            "answers; it does not generate new text like a large language model."
        ),
        "vectorizer": vectorizer,
        "question_matrix": question_matrix,
        "example_record_ids": example_record_ids,
        "records": records,
        "threshold": float(threshold),
        "training_questions": len(question_texts),
        "record_count": len(records),
        "holdout_accuracy": holdout_accuracy,
        "duplicate_questions_detected": len(duplicates),
    }

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, model_path)

    metadata = {
        "model_name": payload["model_name"],
        "model_type": payload["model_type"],
        "uses_pretrained_llm": False,
        "uses_qwen": False,
        "dataset_file": str(dataset_path),
        "records": len(records),
        "question_examples": len(question_texts),
        "similarity_threshold": float(threshold),
        "heldout_question_accuracy": holdout_accuracy,
        "duplicate_questions_detected": len(duplicates),
        "model_file": str(model_path),
        "note": (
            "This is a fitted TF-IDF retrieval model, not a generative LLM. "
            "The held-out metric tests matching question phrasings only."
        ),
    }
    metadata_path = model_path.with_name("training_metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metadata


def load_model(model_path: str | Path = "models/niresh_personal_ai.joblib") -> dict[str, Any]:
    """Load the persisted joblib model payload."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. Run `python train_niresh.py` first."
        )
    return joblib.load(model_path)


def predict(question: str, model: dict[str, Any]) -> dict[str, Any]:
    """Answer a question using deterministic identity-intent resolution, then TF-IDF retrieval."""
    raw_query = (question or "").strip()
    if not raw_query:
        return {
            "answer": ABSTAIN,
            "matched": False,
            "score": 0.0,
            "category": None,
            "source": None,
            "match_type": "abstained",
        }

    records = model.get("records", [])

    # 1. Deterministic identity-intent resolver (runs BEFORE TF-IDF retrieval).
    intent_match = resolve_identity_intent(raw_query, records)
    if intent_match is not None:
        return intent_match

    # 2. Normalized TF-IDF retrieval.
    norm_query = normalize_text(raw_query)
    if not norm_query:
        return {
            "answer": ABSTAIN,
            "matched": False,
            "score": 0.0,
            "category": None,
            "source": None,
            "match_type": "abstained",
        }

    qv = model["vectorizer"].transform([norm_query])
    ranked = _record_scores(
        qv,
        model["question_matrix"],
        model["example_record_ids"],
    )
    if not ranked:
        return {
            "answer": ABSTAIN,
            "matched": False,
            "score": 0.0,
            "category": None,
            "source": None,
            "match_type": "abstained",
        }

    best_id, best_score = ranked[0]
    threshold = float(model.get("threshold", DEFAULT_THRESHOLD))
    if best_score < threshold:
        return {
            "answer": ABSTAIN,
            "matched": False,
            "score": float(best_score),
            "category": None,
            "source": None,
            "match_type": "abstained",
        }

    record_by_id = {str(r["id"]): r for r in records}
    record = record_by_id[best_id]
    return _record_result(record, best_score, "tfidf_retrieval")
