
"""Evaluate grounded answer generation using Vidyaa's RAG components.

This is a standalone benchmark. It does not modify the production assistant.
"""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from app.ai.provider import get_default_provider
from app.ai.rag import FaissVectorStore


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "rag_dataset.json"
REPORT_PATH = BASE_DIR / "reports" / "answer_evaluation.json"

# Each fact group contains alternative acceptable wordings.
# Every group must match for the answer to pass the fact check.
TEST_CASES = [
    {
        "id": "A01",
        "question": "What attendance percentage is required for final exams?",
        "document_ids": ["attendance_policy"],
        "expected_fact_groups": [
            ["75 percent", "75%"],
            ["final examination", "final exam"],
        ],
        "unanswerable": False,
    },
    {
        "id": "A02",
        "question": "How is attendance percentage calculated?",
        "document_ids": ["attendance_policy"],
        "expected_fact_groups": [
            ["classes attended"],
            ["total classes conducted", "total number of classes"],
        ],
        "unanswerable": False,
    },
    {
        "id": "A03",
        "question": "What must students submit for medical leave?",
        "document_ids": ["leave_policy"],
        "expected_fact_groups": [
            ["medical certificate"],
            ["leave application", "application"],
        ],
        "unanswerable": False,
    },
    {
        "id": "A04",
        "question": "How long can students keep borrowed library books?",
        "document_ids": ["library_policy"],
        "expected_fact_groups": [
            ["14 days", "fourteen days"],
        ],
        "unanswerable": False,
    },
    {
        "id": "A05",
        "question": "What documents are needed for a scholarship application?",
        "document_ids": ["scholarship_policy"],
        "expected_fact_groups": [
            ["academic records"],
            ["family income"],
            ["application form"],
        ],
        "unanswerable": False,
    },
    {
        "id": "A06",
        "question": "What is the school's uniform colour?",
        "document_ids": [],
        "expected_fact_groups": [],
        "unanswerable": True,
    },
    {
        "id": "A07",
        "question": "What is the name of the school's principal?",
        "document_ids": [],
        "expected_fact_groups": [],
        "unanswerable": True,
    },
]


SYSTEM_INSTRUCTION = """
You are Vidyaa, a school-policy assistant.

Answer the user's question using ONLY the supplied document context.

Rules:
1. Never invent facts or use outside knowledge.
2. If the context does not contain the answer, clearly say:
   "I could not find this information in the available documents."
3. Cite every factual answer using the source filename in square brackets,
   for example [attendance_policy.txt, p. 1].
4. If the context is insufficient, do not guess.
5. Keep the answer concise and directly answer the question.
"""


def normalize(text: str) -> str:
    text = text.lower().replace("%", " percent")
    return re.sub(r"\s+", " ", text).strip()


def evaluate_case(case, answer, retrieved):
    normalized_answer = normalize(answer)

    fact_results = []
    for alternatives in case["expected_fact_groups"]:
        matched = any(
            normalize(term) in normalized_answer
            for term in alternatives
        )
        fact_results.append(matched)

    facts_passed = (
        all(fact_results) if fact_results else case["unanswerable"]
    )

    citation_present = any(
        item["filename"].lower() in normalized_answer
        for item in retrieved
    )

    abstention_phrases = [
        "could not find",
        "not found in the available documents",
        "not mentioned in the provided documents",
        "information is not available",
        "context does not contain",
        "documents do not specify",
    ]
    abstained = any(
        phrase in normalized_answer for phrase in abstention_phrases
    )

    if case["unanswerable"]:
        passed = abstained
        citation_passed = True  # No source is expected for an abstention.
    else:
        passed = facts_passed
        citation_passed = citation_present

    return {
        "expected_facts_passed": facts_passed,
        "expected_fact_checks": fact_results,
        "citation_present": citation_present,
        "citation_passed": citation_passed,
        "abstained": abstained,
        "expected_abstention": case["unanswerable"],
        "abstention_correct": (
            abstained if case["unanswerable"] else not abstained
        ),
        "passed": passed and citation_passed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=2,
        help="Number of test cases to run (default: 2).",
    )
    args = parser.parse_args()

    if args.limit < 1:
        raise SystemExit("--limit must be at least 1.")

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    corpus = dataset["corpus"]
    cases = TEST_CASES[:args.limit]

    provider = get_default_provider()

    print(f"Loading {len(corpus)} policy documents...")
    document_embeddings = provider.embed_texts(
        [document["text"] for document in corpus]
    )

    id_to_integer = {
        document["id"]: index + 1
        for index, document in enumerate(corpus)
    }

    chunks = []
    for document in corpus:
        chunks.append(
            {
                "document_id": id_to_integer[document["id"]],
                "owner_id": 1,
                "visibility": "private",
                "filename": document["filename"],
                "page_number": document["page_number"],
                "chunk_index": 0,
                "text": document["text"],
            }
        )

    questions = [case["question"] for case in cases]
    print(f"Embedding {len(questions)} test questions...")
    query_embeddings = provider.embed_texts(questions)

    results = []

    with TemporaryDirectory(prefix="vidyaa_answer_eval_") as temp_dir:
        store = FaissVectorStore(store_dir=Path(temp_dir))
        store.add_chunks(chunks, document_embeddings)

        for index, case in enumerate(cases):
            print(
                f"[{index + 1}/{len(cases)}] Evaluating {case['id']}..."
            )

            allowed_ids = {
                id_to_integer[doc_id]
                for doc_id in case["document_ids"]
            }

            retrieved = store.search(
                query_embedding=query_embeddings[index],
                allowed_document_ids=allowed_ids,
                top_k=3,
            )

            if retrieved:
                context = "\n\n".join(
                    (
                        f"Source: {item['filename']}, "
                        f"page {item['page_number']}\n"
                        f"Content: {item['text']}"
                    )
                    for item in retrieved
                )
            else:
                context = "No relevant document passages were retrieved."

            prompt = (
                f"DOCUMENT CONTEXT:\n{context}\n\n"
                f"USER QUESTION:\n{case['question']}\n\n"
                "Answer according to the system instructions."
            )

            response = provider.generate(
                system_instruction=SYSTEM_INSTRUCTION,
                contents=[
                    {"role": "user", "content": prompt}
                ],
                tool_declarations=None,
            )

            answer = response.text.strip()
            if not answer:
                answer = "[EMPTY RESPONSE]"

            evaluation = evaluate_case(case, answer, retrieved)

            result = {
                "id": case["id"],
                "question": case["question"],
                "answer": answer,
                "retrieved_sources": [
                    {
                        "filename": item["filename"],
                        "page_number": item["page_number"],
                        "similarity": item["similarity"],
                    }
                    for item in retrieved
                ],
                **evaluation,
            }
            results.append(result)

            print(
                f"  {'PASS' if evaluation['passed'] else 'FAIL'}"
                f" | citation={evaluation['citation_present']}"
                f" | abstained={evaluation['abstained']}"
            )

    total = len(results)
    passed = sum(item["passed"] for item in results)
    answerable = [r for r in results if not r["expected_abstention"]]
    unanswerable = [r for r in results if r["expected_abstention"]]

    report = {
        "benchmark": "Vidyaa RAG Answer Quality Evaluation",
        "dataset": dataset["dataset_name"],
        "dataset_version": dataset["version"],
        "model": provider.model_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "test_count": total,
        "metrics": {
            "overall_pass_rate": round(passed / total, 4),
            "answerable_count": len(answerable),
            "answerable_fact_pass_rate": (
                round(
                    sum(r["expected_facts_passed"] for r in answerable)
                    / len(answerable),
                    4,
                )
                if answerable else None
            ),
            "answerable_citation_rate": (
                round(
                    sum(r["citation_present"] for r in answerable)
                    / len(answerable),
                    4,
                )
                if answerable else None
            ),
            "unanswerable_count": len(unanswerable),
            "correct_abstention_rate": (
                round(
                    sum(r["abstention_correct"] for r in unanswerable)
                    / len(unanswerable),
                    4,
                )
                if unanswerable else None
            ),
        },
        "results": results,
        "limitations": [
            "Synthetic school-policy documents, not real institutional policies.",
            "Expected-fact checks use keyword alternatives and may miss valid paraphrases.",
            "Citation checks verify filename presence, not full citation correctness.",
            "This benchmark evaluates standalone retrieval-grounded generation, "
            "not the complete production assistant orchestration.",
        ],
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nEvaluation complete.")
    print(f"Passed: {passed}/{total}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
