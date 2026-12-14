
import argparse
import csv
import inspect
import json
import time

from pathlib import Path
from datetime import datetime, timezone

from backend.rag_engine import RAGEngine

from evaluation.metrics import (
    evaluate_response,
    calculate_summary
)


BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "reports"

WEB_DATA_DIR = BASE_DIR / "docs" / "assets"

EXPERIMENT_DIR = REPORT_DIR / "experiments"


def print_banner():

    print("=" * 72)
    print("RAG INSIGHT V2")
    print("Advanced RAG Evaluation Intelligence Suite")
    print("AgenticX Internship | Project 02")
    print("=" * 72)


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="RAG Insight Evaluation Engine"
    )

    parser.add_argument(
        "--dataset",
        choices=["sample", "nist"],
        default="nist"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=4
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--strategy",
        choices=["fixed", "recursive"],
        default="fixed"
    )

    return parser.parse_args()


def load_dataset(dataset_name, limit=None):

    filename = (
        "nist_benchmark.json"
        if dataset_name == "nist"
        else "questions.json"
    )

    path = BASE_DIR / "datasets" / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    with path.open(
        "r", encoding="utf-8-sig"
    ) as file:

        dataset = json.load(file)

    if not isinstance(dataset, list):
        raise ValueError(
            "Dataset must be a JSON list."
        )

    if len(dataset) < 30:
        raise ValueError(
            "At least 30 questions are required."
        )

    ids = set()

    for item in dataset:

        required = {
            "id",
            "question",
            "answerable",
            "expected_answer",
            "keywords"
        }

        if not required.issubset(item):
            raise ValueError(
                f"Invalid test case: {item}"
            )

        if item["id"] in ids:
            raise ValueError(
                "Duplicate question ID."
            )

        ids.add(item["id"])

        if item["answerable"]:

            expected = item.get(
                "expected_pages",
                item.get("sources", [])
            )

            if not expected or not item["keywords"]:
                raise ValueError(
                    f"Missing labels: {item['id']}"
                )

    if not any(
        not item["answerable"]
        for item in dataset
    ):
        raise ValueError(
            "Dataset requires unanswerable questions."
        )

    if limit is not None:

        if limit < 2:
            raise ValueError(
                "Limit must be at least 2."
            )

        answerable = [
            item for item in dataset
            if item["answerable"]
        ]

        unanswerable = [
            item for item in dataset
            if not item["answerable"]
        ]

        dataset = (
            answerable[:limit - 1]
            + unanswerable[:1]
        )

    return dataset


def initialize_engine(dataset_name, strategy):

    print("\nInitializing evaluation engine...")

    parameters = inspect.signature(
        RAGEngine
    ).parameters

    if "strategy" in parameters:

        engine = RAGEngine(
            strategy=strategy
        )

    else:

        if strategy != "fixed":
            raise RuntimeError(
                "Current backend does not support "
                "recursive chunking yet."
            )

        engine = RAGEngine()

    if dataset_name == "nist":

        directory = BASE_DIR / "corpus"
        documents = sorted(
            directory.glob("*.pdf")
        )

    else:

        directory = BASE_DIR / "sample_data"
        documents = sorted(
            directory.glob("*.txt")
        )

    if not documents:
        raise FileNotFoundError(
            f"No documents found in {directory}"
        )

    start = time.perf_counter()

    for document in documents:

        print(f"Indexing: {document.name}")

        engine.add_document(
            str(document)
        )

    indexing_seconds = (
        time.perf_counter() - start
    )

    print(
        f"Indexing completed in "
        f"{indexing_seconds:.2f}s"
    )

    return engine, indexing_seconds


def run_evaluation(engine, dataset, top_k):

    results = []

    parameters = inspect.signature(
        engine.answer_question
    ).parameters

    if "retrieved_results" not in parameters:
        raise RuntimeError(
            "Backend upgrade required: "
            "answer_question must accept "
            "retrieved_results so retrieval "
            "and generation can be measured "
            "independently."
        )

    total = len(dataset)

    for index, test_case in enumerate(
        dataset, start=1
    ):

        question = test_case["question"]

        print("\n" + "-" * 72)

        print(f"TEST {index}/{total}")

        print(f"Question: {question}")

        retrieval_start = time.perf_counter()

        retrieved = engine.retrieve(
            question,
            top_k=top_k
        )

        retrieval_seconds = (
            time.perf_counter()
            - retrieval_start
        )

        generation_start = time.perf_counter()

        response = engine.answer_question(
            question,
            retrieved_results=retrieved
        )

        generation_seconds = (
            time.perf_counter()
            - generation_start
        )

        result = evaluate_response(
            test_case=test_case,
            answer=response["answer"],
            citations=response.get(
                "citations", []
            ),
            retrieved_sources=retrieved,
            latency=(
                retrieval_seconds
                + generation_seconds
            ),
            retrieval_seconds=retrieval_seconds,
            generation_seconds=generation_seconds,
            top_k=top_k
        )

        results.append(result)

        print(
            f"Answer: {response['answer']}"
        )

        print(
            f"Retrieval F1: "
            f"{result['retrieval_f1']}"
        )

        print(
            f"Generation keyword score: "
            f"{result['keyword_accuracy']}"
        )

        print(
            f"Retrieval: "
            f"{retrieval_seconds:.3f}s"
        )

        print(
            f"Generation: "
            f"{generation_seconds:.3f}s"
        )

        print(
            f"Failure type: "
            f"{result['failure_type']}"
        )

        print(
            "PASS" if result["passed"]
            else "FAIL"
        )

    return results


def create_interpretation(summary):

    retrieval = summary.get(
        "retrieval_f1"
    )

    generation = summary.get(
        "answer_keyword_accuracy"
    )

    abstention = summary.get(
        "abstention_rate"
    )

    lines = []

    if retrieval is not None:

        lines.append(
            f"Mean retrieval F1 was "
            f"{retrieval:.2%} on the "
            "annotated answerable questions."
        )

    if generation is not None:

        lines.append(
            f"Expected keyword coverage was "
            f"{generation:.2%}. This is a "
            "lexical proxy, not verified "
            "factual correctness."
        )

    if abstention is not None:

        lines.append(
            f"The system correctly abstained "
            f"on {abstention:.2%} of "
            "unanswerable questions."
        )

    failures = summary.get(
        "failure_distribution", {}
    )

    if failures:

        largest = max(
            failures,
            key=failures.get
        )

        lines.append(
            f"The most frequent primary failure "
            f"category was {largest}, with "
            f"{failures[largest]} cases."
        )

    lines.append(
        "Results depend on the selected corpus, "
        "reference labels, model, retrieval "
        "configuration and test environment."
    )

    return lines


def save_reports(
    results,
    summary,
    engine,
    args,
    indexing_seconds
):

    for directory in [
        REPORT_DIR,
        WEB_DATA_DIR,
        EXPERIMENT_DIR
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    generated_at = datetime.now(
        timezone.utc
    )

    experiment_id = (
        generated_at.strftime(
            "%Y%m%d_%H%M%S_%f"
        )
        + f"_{args.dataset}"
        + f"_{args.strategy}"
        + f"_k{args.top_k}"
    )

    report = {
        "schema_version": "2.0",

        "project": "RAG Insight V2",

        "evaluated_system": "DocuMind AI",

        "evaluation_target":
            "Python and Ollama",

        "experiment_id": experiment_id,

        "dataset": args.dataset,

        "strategy": args.strategy,

        "top_k": args.top_k,

        "is_partial_run": (
            args.limit is not None
        ),

        "generation_model": engine.model_name,

        "embedding_model": engine.embedding_model,

        "generated_at":
            generated_at.isoformat(),

        "indexing_seconds":
            indexing_seconds,

        "metrics": summary,

        "interpretation":
            create_interpretation(summary),

        "limitations": [
            "Reference pages may not exhaust "
            "all relevant evidence.",

            "Keyword and token scores are "
            "lexical generation proxies.",

            "Unsupported answer risk is not "
            "a verified hallucination rate.",

            "Timing depends on hardware and "
            "model warm-up.",

            "Ranked evidence is deduplicated "
            "at the annotated source or page level."
        ],

        "results": results
    }

    experiment_path = (
        EXPERIMENT_DIR
        / f"{experiment_id}.json"
    )

    paths = [experiment_path]

    if not args.limit:

        paths.extend([
            REPORT_DIR
            / "evaluation_report.json",

            WEB_DATA_DIR
            / "evaluation_report.json"
        ])

    for path in paths:

        path.write_text(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

    fields = [
        "id",
        "category",
        "question",
        "answerable",
        "expected_answer",
        "generated_answer",
        "evaluation_level",
        "retrieval_precision",
        "retrieval_recall",
        "retrieval_f1",
        "mrr",
        "hit_rate",
        "ndcg",
        "keyword_accuracy",
        "token_f1",
        "exact_match",
        "citation_accuracy",
        "citation_precision",
        "citation_recall",
        "abstained",
        "false_abstention",
        "unsupported_answer_risk",
        "retrieval_passed",
        "generation_passed",
        "retrieval_seconds",
        "generation_seconds",
        "latency_seconds",
        "failure_type",
        "passed"
    ]

    csv_path = (
        EXPERIMENT_DIR
        / f"{experiment_id}.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(results)

    if not args.limit:

        import shutil

        shutil.copyfile(
            csv_path,
            REPORT_DIR
            / "evaluation_report.csv"
        )

    print("\nReports generated:")

    for path in paths:
        print(path)

    print(csv_path)


def display_summary(summary):

    print("\n" + "=" * 72)

    print("FINAL EVALUATION SUMMARY")

    print("=" * 72)

    for name, value in summary.items():

        label = name.replace(
            "_", " "
        ).title()

        if value is None:

            print(f"{label}: N/A")

        elif isinstance(value, dict):

            print(f"\n{label}:")

            for key, count in value.items():
                print(f"  {key}: {count}")

        elif name.endswith("_seconds"):

            print(f"{label}: {value:.3f}s")

        elif isinstance(value, int):

            print(f"{label}: {value}")

        else:

            print(f"{label}: {value:.2%}")

    print("\nINTERPRETATION")

    for line in create_interpretation(
        summary
    ):
        print(f"- {line}")


def main():

    print_banner()

    args = parse_arguments()

    if not 1 <= args.top_k <= 20:
        raise ValueError(
            "Top-K must be between 1 and 20."
        )

    dataset = load_dataset(
        args.dataset,
        args.limit
    )

    print(
        f"\nLoaded {len(dataset)} questions."
    )

    engine, indexing_seconds = (
        initialize_engine(
            args.dataset,
            args.strategy
        )
    )

    results = run_evaluation(
        engine,
        dataset,
        args.top_k
    )

    summary = calculate_summary(
        results
    )

    display_summary(summary)

    save_reports(
        results,
        summary,
        engine,
        args,
        indexing_seconds
    )

    print(
        "\nEvaluation completed successfully."
    )


if __name__ == "__main__":
    main()
