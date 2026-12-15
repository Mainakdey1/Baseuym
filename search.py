
from sentence_transformers import SentenceTransformer
from database import get_connection

# Load the same embedding model used during ingestion
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def search_similar_chunks(query: str, top_k: int = 3, threshold: float = 0.60):
    # 1. Convert the user's query into an embedding
    query_embedding = embedding_model.encode(query)

    # 2. Connect to Neon
    conn = get_connection()

    try:
        with conn.cursor() as cur:
            # 3. Find the most similar document chunks
            cur.execute(
                """
                SELECT
                    id,
                    content,
                    1 - (embedding <=> %s::vector) AS similarity
                FROM document_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (query_embedding, query_embedding, top_k)
            )

            results = cur.fetchall()

        # 4. Return results in a convenient format
        return [
            {
                "id": row[0],
                "content": row[1],
                "similarity": float(row[2])
            }
            for row in results
            if float(row[2]) >= threshold
        ]

    finally:
        conn.close()


if __name__ == "__main__":
    query = "How many annual leave days do employees get?"

    results = search_similar_chunks(query)

    for result in results:
        print(f"\nID: {result['id']}")
        print(f"Content: {result['content']}")
        print(f"Similarity: {result['similarity']:.4f}")
