
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=api_key)

try:
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents="Explain Retrieval-Augmented Generation (RAG) in 3 sentences."
    )

    print("Gemini API call successful!")
    print("-" * 50)
    print(response.text)
    print("-" * 50)

except Exception as e:
    print(f"Gemini API call failed: {e}")
