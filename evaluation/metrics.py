
import re
import math

from collections import Counter
from statistics import mean


def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def safe_average(values):
    valid = [
        value for value in values
        if value is not None
    ]
    return mean(valid) if valid else None


def calculate_f1(precision, recall):
    if precision is None or recall is None:
        return None

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )


def keyword_accuracy(answer, keywords):
    if not keywords:
        return None

    normalized = normalize_text(answer)

    matched = sum(
        normalize_text(keyword) in normalized
        for keyword in keywords
    )

    return matched / len(keywords)


def token_f1(answer, expected_answer):
    actual = Counter(
        normalize_text(answer).split()
    )

    expected = Counter(
        normalize_text(expected_answer).split()
    )

    if not expected:
        return None

    if not actual:
        return 0.0

    overlap = sum(
        (actual & expected).values()
    )

    precision = overlap / sum(actual.values())
    recall = overlap / sum(expected.values())

    return calculate_f1(precision, recall)


def exact_match(answer, expected_answer):
    return float(
        normalize_text(answer)
        == normalize_text(expected_answer)
    )


def evidence_keys(items, page_level=False):
    keys = []

    for item in items:

        if isinstance(item, str):
            key = item

        elif page_level:
            key = (
                item.get("source"),
                item.get("page")
            )

        else:
            key = item.get("source")

        if key not in keys:
            keys.append(key)

    return keys


def retrieval_precision(retrieved, expected):
    retrieved = set(retrieved)
    expected = set(expected)

    if not expected:
        return None

    if not retrieved:
        return 0.0

    return len(
        retrieved & expected
    ) / len(retrieved)


def retrieval_recall(retrieved, expected):
    retrieved = set(retrieved)
    expected = set(expected)

    if not expected:
        return None

    return len(
        retrieved & expected
    ) / len(expected)


def reciprocal_rank(retrieved, expected):
    expected = set(expected)

    if not expected:
        return None

    for rank, item in enumerate(
        retrieved, start=1
    ):
        if item in expected:
            return 1.0 / rank

    return 0.0


def hit_rate(retrieved, expected):
    if not expected:
        return None

    return float(
        bool(set(retrieved) & set(expected))
    )


def ndcg_at_k(retrieved, expected, k=4):
    expected = set(expected)

    if not expected:
        return None

    ranked = list(
        dict.fromkeys(retrieved)
    )[:k]

    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, item in enumerate(ranked)
        if item in expected
    )

    ideal_count = min(len(expected), k)

    idcg = sum(
        1.0 / math.log2(rank + 2)
        for rank in range(ideal_count)
    )

    return dcg / idcg if idcg else 0.0


def citation_accuracy(cited, expected):
    return float(
        set(cited) == set(expected)
    )


def citation_precision(cited, expected):
    return retrieval_precision(cited, expected)


def citation_recall(cited, expected):
    return retrieval_recall(cited, expected)


def detect_abstention(answer, citations):
    if citations:
        return False

    normalized = normalize_text(answer)

    accepted = {
        "information not found",
        "information not found in the uploaded documents",
        "information not found in uploaded documents",
        "information not found in the documents",
        "i don t know",
        "i do not know"
    }

    return normalized in accepted


def classify_failure(
    answerable,
    abstained,
    hit,
    keyword_score,
    citation_score
):
    if not answerable:
        return (
            "none"
            if abstained
            else "unanswerable_response"
        )

    if hit == 0:
        return "retrieval_failure"

    if abstained:
        return "false_abstention"

    if keyword_score != 1.0:
        return "answer_keyword_mismatch"

    if citation_score != 1.0:
        return "citation_mismatch"

    return "none"


def evaluate_response(
    test_case,
    answer,
    citations,
    retrieved_sources,
    latency,
    retrieval_seconds=None,
    generation_seconds=None,
    top_k=4
):
    answerable = test_case["answerable"]

    page_level = "expected_pages" in test_case

    expected_items = (
        test_case.get("expected_pages", [])
        if page_level
        else test_case.get("sources", [])
    )

    expected = evidence_keys(
        expected_items,
        page_level
    )

    retrieved = evidence_keys(
        retrieved_sources[:top_k],
        page_level
    )

    cited = evidence_keys(
        citations,
        page_level
    )

    precision = retrieval_precision(
        retrieved, expected
    )

    recall = retrieval_recall(
        retrieved, expected
    )

    hit = hit_rate(
        retrieved, expected
    )

    keywords = keyword_accuracy(
        answer,
        test_case.get("keywords", [])
    ) if answerable else None

    similarity = token_f1(
        answer,
        test_case["expected_answer"]
    ) if answerable else None

    exact = exact_match(
        answer,
        test_case["expected_answer"]
    ) if answerable else None

    citation_score = citation_accuracy(
        cited, expected
    ) if answerable else None

    abstained = detect_abstention(
        answer, citations
    )

    retrieval_passed = (
        bool(hit)
        if answerable
        else None
    )

    generation_passed = (
        keywords == 1.0 and not abstained
        if answerable
        else abstained
    )

    passed = (
        retrieval_passed
        and generation_passed
        and citation_score == 1.0
        if answerable
        else abstained
    )

    return {
        "id": test_case["id"],
        "category": test_case.get(
            "category",
            "answerable" if answerable
            else "unanswerable"
        ),
        "question": test_case["question"],
        "expected_answer": test_case["expected_answer"],
        "generated_answer": answer,
        "answerable": answerable,

        "evaluation_level": (
            "page" if page_level else "source"
        ),

        "expected_sources": evidence_keys(
            expected_items
        ),

        "expected_pages": test_case.get(
            "expected_pages", []
        ),

        "retrieved_sources": evidence_keys(
            retrieved_sources
        ),

        "retrieved_passages": retrieved_sources,

        "cited_sources": evidence_keys(
            citations
        ),

        "citations": citations,

        "retrieval_precision": precision,
        "retrieval_recall": recall,

        "retrieval_f1": calculate_f1(
            precision, recall
        ),

        "mrr": reciprocal_rank(
            retrieved, expected
        ),

        "hit_rate": hit,

        "ndcg": ndcg_at_k(
            retrieved, expected, top_k
        ),

        "keyword_accuracy": keywords,
        "token_f1": similarity,
        "exact_match": exact,

        "citation_accuracy": citation_score,

        "citation_precision": citation_precision(
            cited, expected
        ),

        "citation_recall": citation_recall(
            cited, expected
        ),

        "abstained": abstained,

        "false_abstention": (
            answerable and abstained
        ),

        "unsupported_answer_risk": (
            not answerable and not abstained
        ),

        "retrieval_passed": retrieval_passed,
        "generation_passed": generation_passed,

        "retrieval_seconds": retrieval_seconds,
        "generation_seconds": generation_seconds,

        "latency_seconds": round(latency, 3),

        "failure_type": classify_failure(
            answerable,
            abstained,
            hit,
            keywords,
            citation_score
        ),

        "passed": bool(passed)
    }


def calculate_summary(results):

    answerable = [
        row for row in results
        if row["answerable"]
    ]

    unanswerable = [
        row for row in results
        if not row["answerable"]
    ]

    def avg(rows, key):
        return safe_average([
            row.get(key)
            for row in rows
        ])

    failures = Counter(
        row["failure_type"]
        for row in results
        if row["failure_type"] != "none"
    )

    return {
        "total_questions": len(results),

        "answerable_questions": len(answerable),

        "unanswerable_questions": len(unanswerable),

        "passed_questions": sum(
            row["passed"] for row in results
        ),

        "failed_questions": sum(
            not row["passed"] for row in results
        ),

        "overall_pass_rate": avg(
            results, "passed"
        ),

        "retrieval_pass_rate": avg(
            answerable, "retrieval_passed"
        ),

        "generation_pass_rate": avg(
            results, "generation_passed"
        ),

        "answer_keyword_accuracy": avg(
            answerable, "keyword_accuracy"
        ),

        "answer_token_f1": avg(
            answerable, "token_f1"
        ),

        "exact_match_rate": avg(
            answerable, "exact_match"
        ),

        "retrieval_precision": avg(
            answerable, "retrieval_precision"
        ),

        "retrieval_recall": avg(
            answerable, "retrieval_recall"
        ),

        "retrieval_f1": avg(
            answerable, "retrieval_f1"
        ),

        "mrr": avg(answerable, "mrr"),

        "hit_rate": avg(
            answerable, "hit_rate"
        ),

        "ndcg": avg(answerable, "ndcg"),

        "citation_accuracy": avg(
            answerable, "citation_accuracy"
        ),

        "citation_precision": avg(
            answerable, "citation_precision"
        ),

        "citation_recall": avg(
            answerable, "citation_recall"
        ),

        "abstention_rate": avg(
            unanswerable, "abstained"
        ),

        "false_abstention_rate": avg(
            answerable, "false_abstention"
        ),

        "unsupported_answer_risk_rate": avg(
            unanswerable,
            "unsupported_answer_risk"
        ),

        "average_retrieval_seconds": avg(
            results, "retrieval_seconds"
        ),

        "average_generation_seconds": avg(
            results, "generation_seconds"
        ),

        "average_latency_seconds": avg(
            results, "latency_seconds"
        ),

        "failure_distribution": dict(failures)
    }
