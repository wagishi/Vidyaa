
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from app.ai.provider import get_default_provider
from app.ai.rag import FaissVectorStore


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_DIR / "evaluation" / "rag_dataset.json"
DEFAULT_OUTPUT = PROJECT_DIR / "evaluation" / "reports" / "rag_evaluation.json"


def load_dataset(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))

    if not data.get("corpus") or not data.get("queries"):
        raise ValueError("Dataset must contain non-empty corpus and queries.")

    document_ids = {item["id"] for item in data["corpus"]}

    for query in data["queries"]:
        relevant_ids = set(query.get("relevant_document_ids", []))
        if not relevant_ids:
            raise ValueError(f"{query.get('id')} has no relevant document IDs.")
        if not relevant_ids.issubset(document_ids):
            raise ValueError(
                f"{query.get('id')} references an unknown document ID."
            )

    return data


def calculate_metrics(results: list[dict]) -> dict:
    total = len(results)
    if total == 0:
        raise ValueError("No evaluation queries were processed.")

    metrics = {}

    for k in (1, 3, 5):
        hits = sum(
            bool(set(item["relevant_document_ids"]) & set(item["retrieved_ids"][:k]))
            for item in results
        )
        metrics[f"recall_at_{k}"] = round(hits / total, 4)

    reciprocal_ranks = []

    for item in results:
        relevant = set(item["relevant_document_ids"])
        rank = next(
            (
                position
                for position, doc_id in enumerate(item["retrieved_ids"], start=1)
                if doc_id in relevant
            ),
            None,
        )
        reciprocal_ranks.append(1 / rank if rank else 0.0)

    metrics["mean_reciprocal_rank"] = round(
        sum(reciprocal_ranks) / total, 4
    )

    return metrics


def run_evaluation(dataset: dict, output_path: Path) -> dict:
    provider = get_default_provider()

    corpus = dataset["corpus"]
    queries = dataset["queries"]

    print(f"Embedding {len(corpus)} documents...")
    document_vectors = provider.embed_texts(
        [item["text"] for item in corpus]
    )

    if len(document_vectors) != len(corpus):
        raise RuntimeError("Document embedding count does not match corpus size.")

    # Use temporary integer IDs because the existing FAISS store expects them.
    id_to_name = {
        index + 1: item["id"]
        for index, item in enumerate(corpus)
    }

    chunks = [
        {
            "document_id": index + 1,
            "owner_id": 0,
            "visibility": "institution",
            "filename": item["filename"],
            "page_number": item.get("page_number"),
            "chunk_index": 0,
            "text": item["text"],
        }
        for index, item in enumerate(corpus)
    ]

    print("Building temporary FAISS index...")

    with TemporaryDirectory(prefix="vidyaa_rag_eval_") as temp_dir:
        vector_store = FaissVectorStore(Path(temp_dir))
        vector_store.add_chunks(chunks, document_vectors)

        print(f"Evaluating {len(queries)} questions...")

        results = []

        for number, query in enumerate(queries, start=1):
            query_vector = provider.embed_texts([query["question"]])[0]

            retrieved = vector_store.search(
                query_embedding=query_vector,
                allowed_document_ids=set(id_to_name.keys()),
                top_k=5,
                min_similarity=-1.0,
            )

            retrieved_ids = [
                id_to_name[int(item["document_id"])]
                for item in retrieved
            ]

            relevant_ids = query["relevant_document_ids"]
            hit = bool(set(relevant_ids) & set(retrieved_ids))

            results.append(
                {
                    "query_id": query["id"],
                    "question": query["question"],
                    "relevant_document_ids": relevant_ids,
                    "retrieved_ids": retrieved_ids,
                    "hit_at_5": hit,
                }
            )

            print(
                f"[{number}/{len(queries)}] {query['id']}: "
                f"{'HIT' if hit else 'MISS'}"
            )

    metrics = calculate_metrics(results)

    report = {
        "benchmark": dataset.get("dataset_name", "Vidyaa RAG Evaluation"),
        "dataset_version": dataset.get("version", "unknown"),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model": provider.model_name,
        "embedding_model": getattr(
            provider, "embedding_model", "unknown"
        ),
        "corpus_size": len(corpus),
        "query_count": len(queries),
        "metrics": metrics,
        "results": results,
        "limitations": [
            "Synthetic benchmark documents, not real institutional policies.",
            "Retrieval metrics do not measure answer correctness or faithfulness.",
            "Results depend on the configured embedding model.",
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Vidyaa RAG retrieval using Gemini and FAISS."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    args = parser.parse_args()

    try:
        dataset = load_dataset(args.dataset)
        report = run_evaluation(dataset, args.output)

        print("\n========== VIDYAA RAG EVALUATION ==========")
        for name, value in report["metrics"].items():
            print(f"{name}: {value:.4f}")

        print(f"\nReport saved to: {args.output}")
        return 0

    except Exception as exc:
        print(f"\nEvaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
