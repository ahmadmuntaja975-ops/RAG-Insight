
import csv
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

DATASET_PATH = (
    BASE_DIR / "datasets" / "questions.json"
)

SAMPLE_DIR = BASE_DIR / "sample_data"

REPORT_DIR = BASE_DIR / "reports"

WEB_DATA_DIR = BASE_DIR / "docs" / "assets"


def print_banner():

    print("=" * 65)

    print("RAG INSIGHT")

    print("Automated RAG Evaluation Suite")

    print("AgenticX Internship | Project 02")

    print("=" * 65)


def load_dataset():

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        dataset = json.load(file)

    if not dataset:
        raise ValueError("Evaluation dataset is empty.")

    return dataset


def initialize_engine():

    print("\nInitializing RAG engine...")

    engine = RAGEngine()

    documents = sorted(
        SAMPLE_DIR.glob("*.txt")
    )

    if not documents:

        raise FileNotFoundError(
            "No sample documents found."
        )

    for document in documents:

        print(f"Indexing: {document.name}")

        engine.add_document(str(document))

    print("Document indexing completed.")

    return engine


def run_evaluation(engine, dataset):

    results = []

    total = len(dataset)

    for index, test_case in enumerate(
        dataset,
        start=1
    ):

        question = test_case["question"]

        print("\n" + "-" * 65)

        print(f"Test {index}/{total}")

        print(f"Question: {question}")

        retrieved = engine.retrieve(
            question,
            top_k=4
        )

        retrieved_sources = [
            item["source"]
            for item in retrieved
        ]

        start_time = time.perf_counter()

        response = engine.answer_question(
            question
        )

        latency = (
            time.perf_counter() - start_time
        )

        answer = response["answer"]

        citations = response.get(
            "citations",
            []
        )

        result = evaluate_response(

            test_case=test_case,

            answer=answer,

            citations=citations,

            retrieved_sources=retrieved_sources,

            latency=latency
        )

        results.append(result)

        print(f"Answer: {answer}")

        print(
            f"Latency: {latency:.2f} seconds"
        )

        status = (
            "PASS" if result["passed"]
            else "FAIL"
        )

        print(f"Result: {status}")

    return results


def save_reports(results, summary, engine):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    WEB_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {

        "project": "RAG Insight",

        "evaluated_system": "DocuMind AI",

        "evaluation_target":
            "Python and Ollama version",

        "generation_model": engine.model_name,

        "embedding_model":
            engine.embedding_model,

        "generated_at":
            datetime.now(timezone.utc).isoformat(),

        "metrics": summary,

        "results": results
    }

    json_path = (
        REPORT_DIR / "evaluation_report.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    web_path = (
        WEB_DATA_DIR / "evaluation_report.json"
    )

    with open(
        web_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    csv_path = (
        REPORT_DIR / "evaluation_report.csv"
    )

    fields = [

        "id",

        "category",

        "question",

        "expected_answer",

        "generated_answer",

        "keyword_accuracy",

        "retrieval_precision",

        "retrieval_recall",

        "retrieval_f1",

        "citation_accuracy",

        "citation_precision",

        "abstained",

        "unsupported_answer_risk",

        "latency_seconds",

        "passed"
    ]

    with open(
        csv_path,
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

    print("\nReports successfully generated.")

    print(json_path)

    print(csv_path)

    print(web_path)


def display_summary(summary):

    print("\n" + "=" * 65)

    print("FINAL EVALUATION SUMMARY")

    print("=" * 65)

    for name, value in summary.items():

        label = name.replace(
            "_",
            " "
        ).title()

        if value is None:

            print(f"{label}: N/A")

        elif name.endswith("_seconds"):

            print(f"{label}: {value:.2f}s")

        elif isinstance(value, int):

            print(f"{label}: {value}")

        else:

            print(f"{label}: {value * 100:.2f}%")


def main():

    print_banner()

    dataset = load_dataset()

    print(
        f"\nLoaded {len(dataset)} test cases."
    )

    engine = initialize_engine()

    results = run_evaluation(
        engine,
        dataset
    )

    summary = calculate_summary(results)

    display_summary(summary)

    save_reports(
        results,
        summary,
        engine
    )

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":

    main()
