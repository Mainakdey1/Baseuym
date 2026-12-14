from sentence_transformers import SentenceTransformer
from database import get_connection

model = SentenceTransformer("all-MiniLM-L6-v2")


def search_documents(query, limit=2):
    # Convert query into an embedding
    query_embedding = model.encode(query)

    conn = get_connection()

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                content,
                1 - (embedding <=> %s::vector) AS similarity
            FROM document_chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
            """,
            (query_embedding, query_embedding, limit)
        )

        results = cur.fetchall()

    conn.close()
    return results


if __name__ == "__main__":
    ##query = "How many vacation days do employees get?"
    query2 = "What healthcare coverage is available?"

    results = search_documents(query2)

    for content, similarity in results:
        print(f"\nSimilarity: {similarity:.4f}")
        print(f"Content: {content}")