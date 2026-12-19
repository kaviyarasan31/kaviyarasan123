"""Evaluate KAVIYARASAN PERSONAL OFFLINE AI on an unseen held-out evaluation set."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from niresh_model import load_model, predict


def evaluate_model(
    model_path: str | Path = "models/niresh_personal_ai.joblib",
    eval_path: str | Path = "dataset/eval_questions.jsonl",
    output_path: str | Path | None = "models/evaluation_report.json",
) -> dict[str, Any]:
    """Run evaluation on unseen questions and compute accuracy, precision, recall, and abstention metrics."""
    model = load_model(model_path)
    eval_file = Path(eval_path)
    if not eval_file.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {eval_file}")

    cases: list[dict[str, Any]] = []
    with eval_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            cases.append(json.loads(line))

    total = len(cases)
    overall_correct = 0

    in_scope_total = 0
    in_scope_answered = 0
    in_scope_correct = 0
    false_abstentions = 0

    out_of_scope_total = 0
    true_abstentions = 0
    false_positives = 0

    details: list[dict[str, Any]] = []

    for case in cases:
        question = case["question"]
        expected_id = case["expected_id"]
        result = predict(question, model)
        predicted_id = result.get("record_id") if result["matched"] else None

        is_correct = predicted_id == expected_id
        if is_correct:
            overall_correct += 1

        if expected_id is not None:
            in_scope_total += 1
            if result["matched"]:
                in_scope_answered += 1
                if is_correct:
                    in_scope_correct += 1
            else:
                false_abstentions += 1
        else:
            out_of_scope_total += 1
            if not result["matched"]:
                true_abstentions += 1
            else:
                false_positives += 1

        details.append({
            "question": question,
            "type": case.get("type", "unknown"),
            "expected_id": expected_id,
            "predicted_id": predicted_id,
            "matched": result["matched"],
            "match_type": result.get("match_type"),
            "score": round(float(result["score"]), 4),
            "correct": is_correct,
        })

    # Precision among answered queries: how many answered queries returned the right record.
    total_answered = in_scope_answered + false_positives
    precision = (in_scope_correct / total_answered) if total_answered else 0.0
    # Recall among in-scope queries: how many in-scope queries were answered with the right record.
    recall = (in_scope_correct / in_scope_total) if in_scope_total else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    accuracy = (overall_correct / total) if total else 0.0
    abstention_accuracy = (true_abstentions / out_of_scope_total) if out_of_scope_total else 0.0
    false_abstention_rate = (false_abstentions / in_scope_total) if in_scope_total else 0.0

    report = {
        "eval_dataset": str(eval_file),
        "total_cases": total,
        "in_scope_cases": in_scope_total,
        "out_of_scope_cases": out_of_scope_total,
        "overall_accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "abstention_accuracy": abstention_accuracy,
        "false_abstention_rate": false_abstention_rate,
        "true_abstentions": true_abstentions,
        "false_positives": false_positives,
        "false_abstentions": false_abstentions,
        "details": details,
    }

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    res = evaluate_model(
        root / "models" / "niresh_personal_ai.joblib",
        root / "dataset" / "eval_questions.jsonl",
        root / "models" / "evaluation_report.json",
    )
    print(f"Total cases:          {res['total_cases']}")
    print(f"Overall accuracy:     {res['overall_accuracy']:.2%}")
    print(f"Precision:            {res['precision']:.2%}")
    print(f"Recall:               {res['recall']:.2%}")
    print(f"F1 score:             {res['f1_score']:.2%}")
    print(f"Abstention accuracy:  {res['abstention_accuracy']:.2%}")
    print(f"False abstention:     {res['false_abstention_rate']:.2%}")
    for d in res["details"]:
        if not d["correct"]:
            print(
                f"  [MISS] '{d['question']}' -> expected={d['expected_id']}, "
                f"got={d['predicted_id']} (score={d['score']})"
            )
