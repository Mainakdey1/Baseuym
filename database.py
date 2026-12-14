import os
import psycopg

from dotenv import load_dotenv
from pgvector.psycopg import register_vector

load_dotenv()

def get_connection():
    conn = psycopg.connect(
        os.getenv("DATABASE_URL")
    )

    register_vector(conn)
    return conn


