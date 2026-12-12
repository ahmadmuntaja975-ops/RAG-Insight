
import re
from statistics import mean


def normalize_text(text):

    text = str(text).lower()

    text = re.sub(r"[^\w\s]", " ", text)

    return " ".join(text.split())


def keyword_accuracy(answer, keywords):

    if not keywords:
        return None

    answer = normalize_text(answer)

    matched = sum(
        normalize_text(keyword) in answer
        for keyword in keywords
    )

    return matched / len(keywords)


def retrieval_precision(retrieved, expected):

    retrieved = set(retrieved)
    expected = set(expected)

    if not expected:
        return None

    if not retrieved:
        return 0.0

    relevant = retrieved.intersection(expected)

    return len(relevant) / len(retrieved)


def retrieval_recall(retrieved, expected):

    retrieved = set(retrieved)
    expected = set(expected)

    if not expected:
        return None

    relevant = retrieved.intersection(expected)

    return len(relevant) / len(expected)


def calculate_f1(precision, recall):

    if precision is None or recall is None:
        return None

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )


def citation_accuracy(cited, expected):

    cited = set(cited)
    expected = set(expected)

    return float(cited == expected)


def citation_precision(cited, expected):

    cited = set(cited)
    expected = set(expected)

    if not expected:
        return None

    if not cited:
        return 0.0

    return len(
        cited.intersection(expected)
    ) / len(cited)


def detect_abstention(answer, citations):

    answer = normalize_text(answer)

    phrases = [
        "information not found",
        "information_not_found",
        "not found in the uploaded documents"
    ]

    return (
        any(phrase in answer for phrase in phrases)
        and not citations
    )


def safe_average(values):

    values = [
        value for value in values
        if value is not None
    ]

    return mean(values) if values else None


def evaluate_response(
    test_case,
    answer,
    citations,
    retrieved_sources,
    latency
):

    expected_sources = test_case["sources"]

    cited_sources = [
        citation["source"]
        for citation in citations
    ]

    keyword_score = keyword_accuracy(
        answer,
        test_case["keywords"]
    )

    precision = retrieval_precision(
        retrieved_sources,
        expected_sources
    )

    recall = retrieval_recall(
        retrieved_sources,
        expected_sources
    )

    citation_score = citation_accuracy(
        cited_sources,
        expected_sources
    )

    abstained = detect_abstention(
        answer,
        citations
    )

    if test_case["answerable"]:

        passed = (
            keyword_score == 1.0
            and citation_score == 1.0
            and not abstained
        )

    else:

        passed = abstained

    return {

        "id": test_case["id"],

        "category": test_case["category"],

        "question": test_case["question"],

        "expected_answer":
            test_case["expected_answer"],

        "generated_answer": answer,

        "answerable": test_case["answerable"],

        "expected_sources": expected_sources,

        "retrieved_sources":
            list(dict.fromkeys(retrieved_sources)),

        "cited_sources":
            list(dict.fromkeys(cited_sources)),

        "citations": citations,

        "keyword_accuracy": keyword_score,

        "retrieval_precision": precision,

        "retrieval_recall": recall,

        "retrieval_f1": calculate_f1(
            precision,
            recall
        ),

        "citation_accuracy": citation_score,

        "citation_precision": citation_precision(
            cited_sources,
            expected_sources
        ),

        "abstained": abstained,

        "unsupported_answer_risk": (
            not test_case["answerable"]
            and not abstained
        ),

        "latency_seconds": round(latency, 3),

        "passed": passed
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

    return {

        "total_questions": len(results),

        "passed_questions": sum(
            row["passed"] for row in results
        ),

        "failed_questions": sum(
            not row["passed"] for row in results
        ),

        "overall_pass_rate": safe_average([
            float(row["passed"])
            for row in results
        ]),

        "answer_keyword_accuracy": safe_average([
            row["keyword_accuracy"]
            for row in answerable
        ]),

        "retrieval_precision": safe_average([
            row["retrieval_precision"]
            for row in answerable
        ]),

        "retrieval_recall": safe_average([
            row["retrieval_recall"]
            for row in answerable
        ]),

        "retrieval_f1": safe_average([
            row["retrieval_f1"]
            for row in answerable
        ]),

        "citation_accuracy": safe_average([
            row["citation_accuracy"]
            for row in answerable
        ]),

        "citation_precision": safe_average([
            row["citation_precision"]
            for row in answerable
        ]),

        "abstention_rate": safe_average([
            float(row["abstained"])
            for row in unanswerable
        ]),

        "unsupported_answer_risk_rate":
            safe_average([
                float(row["unsupported_answer_risk"])
                for row in unanswerable
            ]),

        "average_latency_seconds":
            safe_average([
                row["latency_seconds"]
                for row in results
            ])
    }
