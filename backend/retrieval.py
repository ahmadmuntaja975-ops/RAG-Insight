
import re
import math
import numpy as np

from collections import Counter


def tokenize(text):

    return re.findall(
        r"\b\w+\b",
        str(text).lower()
    )


class BM25Index:

    def __init__(self, k1=1.5, b=0.75):

        self.k1 = k1
        self.b = b

        self.documents = []
        self.frequencies = []

        self.document_frequency = Counter()

        self.lengths = np.array([])

        self.average_length = 0.0


    def fit(self, documents):

        self.documents = [
            tokenize(document)
            for document in documents
        ]

        self.frequencies = [
            Counter(document)
            for document in self.documents
        ]

        self.document_frequency = Counter()

        for frequency in self.frequencies:

            self.document_frequency.update(
                frequency.keys()
            )

        self.lengths = np.array(
            [
                len(document)
                for document in self.documents
            ],
            dtype=np.float64
        )

        self.average_length = (
            float(np.mean(self.lengths))
            if len(self.lengths)
            else 0.0
        )

        return self


    def score(self, query):

        total = len(self.documents)

        scores = np.zeros(
            total,
            dtype=np.float64
        )

        if not total:
            return scores

        query_terms = set(tokenize(query))

        average_length = max(
            self.average_length,
            1e-12
        )

        for term in query_terms:

            df = self.document_frequency.get(
                term, 0
            )

            if not df:
                continue

            idf = math.log(
                1 + (total - df + 0.5)
                / (df + 0.5)
            )

            for index, frequency in enumerate(
                self.frequencies
            ):

                tf = frequency.get(term, 0)

                if not tf:
                    continue

                denominator = tf + self.k1 * (
                    1 - self.b
                    + self.b
                    * self.lengths[index]
                    / average_length
                )

                scores[index] += (
                    idf
                    * tf
                    * (self.k1 + 1)
                    / denominator
                )

        return scores


def rank_scores(scores, minimum=None):

    ranked = np.argsort(
        -np.asarray(scores),
        kind="stable"
    )

    return [
        int(index)
        for index in ranked
        if minimum is None
        or float(scores[index]) >= minimum
    ]


def reciprocal_rank_fusion(
    dense_ranking,
    sparse_ranking,
    dense_weight=0.5,
    rrf_k=60
):

    if not 0 <= dense_weight <= 1:
        raise ValueError("Invalid fusion weight.")

    if rrf_k <= 0:
        raise ValueError("Invalid RRF constant.")

    scores = {}

    sparse_weight = 1 - dense_weight

    rankings = [
        (dense_ranking, dense_weight),
        (sparse_ranking, sparse_weight)
    ]

    for ranking, weight in rankings:

        if weight == 0:
            continue

        for rank, index in enumerate(
            ranking,
            start=1
        ):

            scores[index] = (
                scores.get(index, 0.0)
                + weight / (rrf_k + rank)
            )

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0])
    )
