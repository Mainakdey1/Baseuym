from sentence_transformers import SentenceTransformer
from sentence_transformers import util

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "I love programming",
    "I enjoy writing code",
    "The weather is beautiful"
]

embeddings = model.encode(sentences)

similarities = util.cos_sim(embeddings, embeddings)

# print(embeddings.shape)
print(similarities)