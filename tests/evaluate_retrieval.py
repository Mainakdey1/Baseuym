
import json
import sys
from pathlib import Path

# Allow importing search.py from the project root
sys.path.append(str(Path(__file__).resolve().parents[1]))

from search import search_similar_chunks


def evaluate():
    with open("tests.json", "r") as file:
        questions = json.load(file)

    passed = 0

    for item in questions:
        query = item["question"]
        expected_keywords = item["expected_keywords"]

        results = search_similar_chunks(query, top_k=3)

        retrieved_text = " ".join(
            result["content"].lower()
            for result in results
        )

        found = (
            any(keyword.lower() in retrieved_text
                for keyword in expected_keywords)
            if expected_keywords else not results
        )

        print(f"\nQuestion: {query}")

        for i, result in enumerate(results, 1):
            print(
                f"{i}. Similarity: {result['similarity']:.4f}"
            )
            print(f"   {result['content'][:200]}")

        print(f"Expected information retrieved: {found}")

        if found:
            passed += 1

    print(f"\nResults: {passed}/{len(questions)}")


if __name__ == "__main__":
    evaluate()
