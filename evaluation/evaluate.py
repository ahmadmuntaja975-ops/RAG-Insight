
import argparse
import csv
import hashlib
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

WEB_EXPERIMENT_DIR = WEB_DATA_DIR / "experiments"


def print_banner():

    print("=" * 75)
    print("RAG INSIGHT V2")
    print("Advanced RAG Evaluation Intelligence Suite")
    print("AgenticX Internship | Project 02")
    print("=" * 75)


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="RAG Insight V2 Evaluation Engine"
    )

    parser.add_argument(
        "--dataset",
        choices=["sample", "nist"],
        default="nist"
    )

    parser.add_argument(
        "--strategy",
        choices=["fixed", "recursive"],
        default="fixed"
    )

    parser.add_argument(
        "--retrieval",
        choices=["dense", "bm25", "hybrid"],
        default="dense"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=4
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.20
    )

    parser.add_argument(
        "--hybrid-weight",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate all six configurations."
    )

    args = parser.parse_args()

    if not 1 <= args.top_k <= 20:
        parser.error("Top-K must be between 1 and 20.")

    if not 0 <= args.threshold <= 1:
        parser.error("Threshold must be between 0 and 1.")

    if not 0 <= args.hybrid_weight <= 1:
        parser.error("Hybrid weight must be between 0 and 1.")

    if args.limit is not None and args.limit < 2:
        parser.error("Limit must be at least 2.")

    return args


def write_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )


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

    dataset = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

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
                f"Duplicate question ID: {item['id']}"
            )

        ids.add(item["id"])

        if not isinstance(item["answerable"], bool):

            raise ValueError(
                "Answerable must be true or false."
            )

        if not item["question"].strip():

            raise ValueError(
                "Empty benchmark question."
            )

        if item["answerable"]:

            expected = item.get(
                "expected_pages",
                item.get("sources", [])
            )

            if not expected or not item["keywords"]:

                raise ValueError(
                    f"Missing labels: {item['id']}"
                )

        item.setdefault(
            "category",
            "answerable"
            if item["answerable"]
            else "unanswerable"
        )

    answerable = [
        item for item in dataset
        if item["answerable"]
    ]

    unanswerable = [
        item for item in dataset
        if not item["answerable"]
    ]

    if not answerable or not unanswerable:

        raise ValueError(
            "Dataset must contain answerable "
            "and unanswerable questions."
        )

    if limit is not None:

        if limit > len(dataset):

            raise ValueError(
                "Limit exceeds dataset size."
            )

        selected = (
            answerable[:limit - 1]
            + unanswerable[:1]
        )

        selected_ids = {
            item["id"] for item in selected
        }

        for item in dataset:

            if len(selected) >= limit:
                break

            if item["id"] not in selected_ids:

                selected.append(item)

                selected_ids.add(item["id"])

        dataset = selected

    return dataset


def dataset_fingerprint(dataset):

    serialized = json.dumps(
        dataset,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def get_documents(dataset_name):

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

    return documents


def corpus_fingerprint(documents):

    digest = hashlib.sha256()

    for document in documents:

        digest.update(
            document.name.encode("utf-8")
        )

        digest.update(
            hashlib.sha256(
                document.read_bytes()
            ).digest()
        )

    return digest.hexdigest()


def initialize_engine(
    dataset_name,
    strategy,
    retrieval_method,
    threshold,
    hybrid_weight
):

    print("\nInitializing evaluation engine...")

    engine = RAGEngine(
        strategy=strategy,
        retrieval_method=retrieval_method,
        threshold=threshold,
        hybrid_weight=hybrid_weight
    )

    documents = get_documents(dataset_name)

    start = time.perf_counter()

    for document in documents:

        print(f"Indexing: {document.name}")

        chunks = engine.add_document(
            str(document)
        )

        print(f"Created {chunks} chunks.")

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

    total = len(dataset)

    for index, test_case in enumerate(
        dataset,
        start=1
    ):

        question = test_case["question"]

        print("\n" + "-" * 75)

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

        result["retrieval_method"] = (
            engine.retrieval_method
        )

        result["strategy"] = engine.strategy

        result["retrieved_passages"] = retrieved

        result["response_status"] = response.get(
            "status",
            "unknown"
        )

        results.append(result)

        print(f"Answer: {response['answer']}")

        print(
            "Retrieval F1:",
            result.get("retrieval_f1")
        )

        print(
            "Generation score:",
            result.get("keyword_accuracy")
        )

        print(
            f"Retrieval time: "
            f"{retrieval_seconds:.3f}s"
        )

        print(
            f"Generation time: "
            f"{generation_seconds:.3f}s"
        )

        print(
            "Failure:",
            result.get("failure_type", "N/A")
        )

        print(
            "PASS"
            if result["passed"]
            else "FAIL"
        )

    return results


def create_interpretation(summary):

    lines = []

    retrieval = summary.get(
        "retrieval_f1"
    )

    generation = summary.get(
        "answer_keyword_accuracy"
    )

    abstention = summary.get(
        "abstention_rate"
    )

    risk = summary.get(
        "unsupported_answer_risk_rate"
    )

    latency = summary.get(
        "average_latency_seconds"
    )

    if retrieval is not None:

        lines.append(
            f"Mean retrieval F1 was "
            f"{retrieval:.2%} against the "
            "annotated relevant evidence."
        )

    if generation is not None:

        lines.append(
            f"Generation keyword coverage "
            f"was {generation:.2%}. "
            "This measures lexical coverage, "
            "not verified factual correctness."
        )

    if abstention is not None:

        lines.append(
            f"The system correctly abstained "
            f"on {abstention:.2%} of deliberately "
            "unanswerable questions."
        )

    if risk is not None:

        lines.append(
            f"Unsupported answer risk proxy "
            f"was {risk:.2%}."
        )

    if latency is not None:

        lines.append(
            f"Average response latency "
            f"was {latency:.3f} seconds."
        )

    failures = summary.get(
        "failure_distribution",
        {}
    )

    failures = {
        name: count
        for name, count in failures.items()
        if count > 0
        and name.lower() not in {
            "none",
            "pass",
            "passed",
            "success",
            "no_failure"
        }
    }

    if failures:

        largest = max(
            failures,
            key=failures.get
        )

        lines.append(
            f"Most frequent failure category: "
            f"{largest}, with "
            f"{failures[largest]} cases."
        )

    lines.append(
        "Results apply to this dataset, corpus, "
        "model and experimental configuration."
    )

    return lines


def save_reports(
    results,
    summary,
    engine,
    args,
    indexing_seconds,
    dataset_hash,
    corpus_hash
):

    for directory in [
        REPORT_DIR,
        WEB_DATA_DIR,
        EXPERIMENT_DIR,
        WEB_EXPERIMENT_DIR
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
        + f"_{engine.strategy}"
        + f"_{engine.retrieval_method}"
        + f"_k{args.top_k}"
    )

    report = {

        "schema_version": "2.1",

        "project": "RAG Insight V2",

        "evaluated_system": "DocuMind AI",

        "evaluation_target": "Python and Ollama",

        "experiment_id": experiment_id,

        "dataset": args.dataset,

        "dataset_hash": dataset_hash,

        "corpus_hash": corpus_hash,

        "strategy": engine.strategy,

        "retrieval_method":
            engine.retrieval_method,

        "retrieval_threshold":
            engine.threshold,

        "hybrid_weight":
            engine.hybrid_weight,

        "top_k": args.top_k,

        "is_partial_run":
            args.limit is not None,

        "generation_model":
            engine.model_name,

        "embedding_model":
            engine.embedding_model,

        "generated_at":
            generated_at.isoformat(),

        "indexing_seconds":
            indexing_seconds,

        "system_stats":
            engine.get_stats(),

        "metrics": summary,

        "interpretation":
            create_interpretation(summary),

        "limitations": [

            "Reference pages may not include "
            "all relevant evidence.",

            "Keyword and token scores are "
            "lexical generation proxies.",

            "Citation validity does not prove "
            "factual entailment.",

            "Unsupported answer risk is not "
            "a verified hallucination rate.",

            "Dense, BM25 and RRF raw scores "
            "are not directly comparable.",

            "Timing depends on hardware, "
            "model warm-up and experiment order.",

            "Evaluation uses annotated source "
            "or page-level evidence."
        ],

        "results": results
    }

    experiment_path = (
        EXPERIMENT_DIR
        / f"{experiment_id}.json"
    )

    write_json(
        experiment_path,
        report
    )

    fields = [

        "id",
        "category",
        "question",
        "answerable",
        "expected_answer",
        "generated_answer",
        "evaluation_level",
        "strategy",
        "retrieval_method",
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
        "response_status",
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

    if args.limit is None:

        write_json(
            WEB_EXPERIMENT_DIR
            / f"{experiment_id}.json",
            report
        )

        write_json(
            REPORT_DIR
            / "evaluation_report.json",
            report
        )

        write_json(
            WEB_DATA_DIR
            / "evaluation_report.json",
            report
        )

        import shutil

        shutil.copyfile(
            csv_path,
            REPORT_DIR
            / "evaluation_report.csv"
        )

    print("\nReports generated:")

    print(experiment_path)

    print(csv_path)

    return report


def display_summary(summary):

    print("\n" + "=" * 75)

    print("FINAL EVALUATION SUMMARY")

    print("=" * 75)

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

        elif isinstance(value, float):

            print(f"{label}: {value:.2%}")

        else:

            print(f"{label}: {value}")

    print("\nINTERPRETATION")

    for line in create_interpretation(summary):

        print(f"- {line}")


def create_comparison(reports, args):

    rows = []

    for report in reports:

        metrics = report["metrics"]

        rows.append({

            "experiment_id":
                report["experiment_id"],

            "strategy":
                report["strategy"],

            "retrieval_method":
                report["retrieval_method"],

            "report_path":
                "experiments/"
                + report["experiment_id"]
                + ".json",

            "indexing_seconds":
                report["indexing_seconds"],

            "total_questions":
                metrics.get("total_questions"),

            "retrieval_precision":
                metrics.get("retrieval_precision"),

            "retrieval_recall":
                metrics.get("retrieval_recall"),

            "retrieval_f1":
                metrics.get("retrieval_f1"),

            "mrr":
                metrics.get("mrr"),

            "ndcg":
                metrics.get("ndcg"),

            "generation_accuracy":
                metrics.get(
                    "answer_keyword_accuracy"
                ),

            "citation_accuracy":
                metrics.get("citation_accuracy"),

            "abstention_rate":
                metrics.get("abstention_rate"),

            "unsupported_answer_risk_rate":
                metrics.get(
                    "unsupported_answer_risk_rate"
                ),

            "overall_pass_rate":
                metrics.get("overall_pass_rate"),

            "average_latency_seconds":
                metrics.get(
                    "average_latency_seconds"
                )
        })

    def find_winners(metric, lower=False):

        eligible = [
            row for row in rows
            if row.get(metric) is not None
        ]

        if not eligible:
            return []

        values = [
            row[metric]
            for row in eligible
        ]

        best = (
            min(values)
            if lower
            else max(values)
        )

        return [
            {
                "strategy": row["strategy"],
                "retrieval_method":
                    row["retrieval_method"],
                "value": row[metric],
                "experiment_id":
                    row["experiment_id"]
            }
            for row in eligible
            if abs(row[metric] - best) < 1e-9
        ]

    winners = {

        "best_retrieval":
            find_winners("retrieval_f1"),

        "best_generation":
            find_winners("generation_accuracy"),

        "best_abstention":
            find_winners("abstention_rate"),

        "best_overall":
            find_winners("overall_pass_rate"),

        "lowest_unsupported_risk":
            find_winners(
                "unsupported_answer_risk_rate",
                lower=True
            ),

        "fastest":
            find_winners(
                "average_latency_seconds",
                lower=True
            )
    }

    interpretation = []

    for category, selected in winners.items():

        if not selected:
            continue

        configurations = ", ".join(
            item["strategy"]
            + " / "
            + item["retrieval_method"]
            for item in selected
        )

        value = selected[0]["value"]

        formatted = (
            f"{value:.3f}s"
            if category == "fastest"
            else f"{value:.2%}"
        )

        interpretation.append(
            f"{category.replace('_', ' ').title()}: "
            f"{configurations} ({formatted})."
        )

    comparison = {

        "project": "RAG Insight V2",

        "generated_at":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "dataset": args.dataset,

        "dataset_hash":
            reports[0]["dataset_hash"],

        "corpus_hash":
            reports[0]["corpus_hash"],

        "top_k": args.top_k,

        "retrieval_threshold":
            args.threshold,

        "hybrid_weight":
            args.hybrid_weight,

        "is_partial_run":
            args.limit is not None,

        "total_experiments":
            len(reports),

        "total_evaluations":
            sum(
                len(report["results"])
                for report in reports
            ),

        "experiments": rows,

        "winners": winners,

        "interpretation": interpretation,

        "limitations": [

            "Winners apply only to the tested "
            "configurations and reference labels.",

            "Generation scores are lexical proxies.",

            "Sequential timing may be affected "
            "by model warm-up."
        ]
    }

    filename = (
        "comparison_preview.json"
        if args.limit is not None
        else "experiment_comparison.json"
    )

    write_json(
        REPORT_DIR / filename,
        comparison
    )

    if args.limit is None:

        write_json(
            WEB_DATA_DIR / filename,
            comparison
        )

    csv_path = (
        REPORT_DIR
        / filename.replace(".json", ".csv")
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()

        writer.writerows(rows)

    print("\n" + "=" * 75)

    print("EXPERIMENT COMPARISON")

    print("=" * 75)

    for line in interpretation:

        print(line)

    print(
        "\nTotal evaluations:",
        comparison["total_evaluations"]
    )

    return comparison


def create_evaluation_note(
    comparison,
    reports
):

    lines = [

        "# RAG Insight V2 — Evaluation Report",

        "",

        "## Experimental Setup",

        "",

        f"- Dataset: {comparison['dataset']}",

        f"- Experiments: "
        f"{comparison['total_experiments']}",

        f"- Total evaluations: "
        f"{comparison['total_evaluations']}",

        f"- Top-K: {comparison['top_k']}",

        f"- Generation model: "
        f"{reports[0]['generation_model']}",

        f"- Embedding model: "
        f"{reports[0]['embedding_model']}",

        "- Chunking: Fixed and recursive.",

        "- Retrieval: Dense, BM25 and Hybrid.",

        "",

        "## Results",

        "",

        "| Chunking | Retrieval | Retrieval F1 | "
        "Generation | Abstention | Pass Rate | "
        "Latency |",

        "|---|---|---:|---:|---:|---:|---:|"
    ]

    def percent(value):

        return (
            f"{value:.2%}"
            if value is not None
            else "N/A"
        )

    for row in comparison["experiments"]:

        latency = row.get(
            "average_latency_seconds"
        )

        latency_text = (
            f"{latency:.3f}s"
            if latency is not None
            else "N/A"
        )

        lines.append(

            f"| {row['strategy']} "

            f"| {row['retrieval_method']} "

            f"| {percent(row['retrieval_f1'])} "

            f"| {percent(row['generation_accuracy'])} "

            f"| {percent(row['abstention_rate'])} "

            f"| {percent(row['overall_pass_rate'])} "

            f"| {latency_text} |"
        )

    lines.extend([
        "",
        "## Interpretation",
        ""
    ])

    for line in comparison["interpretation"]:

        lines.append(f"- {line}")

    lines.extend([
        "",
        "## Limitations",
        ""
    ])

    for line in comparison["limitations"]:

        lines.append(f"- {line}")

    lines.extend([

        "",

        "## Reproducibility",

        "",

        "```powershell",

        "python -m evaluation.evaluate "
        "--dataset nist --all --top-k 4",

        "```",

        "",

        "All reported values were generated "
        "from executed benchmark experiments."
    ])

    path = REPORT_DIR / "EVALUATION.md"

    path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print(
        f"\nEvaluation note generated: {path}"
    )


def main():

    print_banner()

    args = parse_arguments()

    dataset = load_dataset(
        args.dataset,
        args.limit
    )

    dataset_hash = dataset_fingerprint(
        dataset
    )

    documents = get_documents(
        args.dataset
    )

    corpus_hash = corpus_fingerprint(
        documents
    )

    print(
        f"\nLoaded {len(dataset)} questions."
    )

    if args.all:

        configurations = [

            (strategy, method)

            for strategy in [
                "fixed",
                "recursive"
            ]

            for method in [
                "dense",
                "bm25",
                "hybrid"
            ]
        ]

    else:

        configurations = [
            (
                args.strategy,
                args.retrieval
            )
        ]

    reports = []

    for index, configuration in enumerate(
        configurations,
        start=1
    ):

        strategy, method = configuration

        print("\n" + "=" * 75)

        print(
            f"EXPERIMENT {index}/"
            f"{len(configurations)}"
        )

        print(f"Chunking: {strategy}")

        print(f"Retrieval: {method}")

        print(f"Top-K: {args.top_k}")

        print("=" * 75)

        engine, indexing_seconds = (
            initialize_engine(
                args.dataset,
                strategy,
                method,
                args.threshold,
                args.hybrid_weight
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

        report = save_reports(
            results,
            summary,
            engine,
            args,
            indexing_seconds,
            dataset_hash,
            corpus_hash
        )

        reports.append(report)

        engine.reset()

    if args.all:

        comparison = create_comparison(
            reports,
            args
        )

        if args.limit is None:

            create_evaluation_note(
                comparison,
                reports
            )

    print("\n" + "=" * 75)

    print("ALL REQUESTED EVALUATIONS COMPLETED")

    print("=" * 75)


if __name__ == "__main__":

    main()
