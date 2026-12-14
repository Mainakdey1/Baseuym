from sentence_transformers import SentenceTransformer
from database import get_connection

model = SentenceTransformer("all-MiniLM-L6-v2")

documents = [
    "Employees receive 20 days of paid annual leave.",
    "Employees can work remotely three days a week.",
    "The company provides medical insurance to employees."
]

# Generate embeddings
embeddings = model.encode(documents)

# Insert into PostgreSQL
conn = get_connection()

with conn.cursor() as cur:
    for content, embedding in zip(documents, embeddings):
        cur.execute(
            """
            INSERT INTO document_chunks (content, embedding)
            VALUES (%s, %s)
            """,
            (content, embedding)
        )

conn.commit()
conn.close()

print("Documents and embeddings inserted successfully!")