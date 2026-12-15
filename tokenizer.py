def tokenize(text: str) -> list[str]:
    return text.lower().split()

from collections import Counter

def term_frequency(tokens: list[str]) -> dict:
    return Counter(tokens)

import math

def calculate_idf(total_docs: int, doc_freq: int) -> float:
    return math.log(
        1 + (total_docs - doc_freq + 0.5) / (doc_freq + 0.5)
    )

documents = [
    "employees receive annual leave",
    "employees receive parental leave",
    "parental leave is available",
]
from collections import defaultdict

def calculate_document_frequency(documents: list[str]) -> dict:
    res = defaultdict(int)

    for document in documents:
        tokens = set(tokenize(document))

        for token in tokens:
            res[token] += 1

    return res

def calculate_average_document_length(documents: list[str]) -> float:
    res = 0
    for document in documents:
        token_count = len(tokenize(document))
        res += token_count
    return res / len(documents)


def calculate_bm25(
    query: str,
    document: str,
    doc_freq: dict,
    total_docs: int,
    avgdl: float,
    k1: float = 1.5,
    b: float = 0.75
) -> float:

    query_tokens = tokenize(query)
    document_tokens = tokenize(document)

    tf = term_frequency(document_tokens)

    score = 0.0

    for token in query_tokens:
        tf = term_frequency(query_tokens)