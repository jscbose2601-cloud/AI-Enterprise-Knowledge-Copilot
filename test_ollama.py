import ollama
text = "employee must apply for leave before taking leave"
response = ollama.embeddings(
    model="nomic-embed-text",
    prompt = text
)
embedding = response["embedding"]

print("embedding generated successfully")
print("vector dimensions:",len(embedding))
print("first 5 values:",embedding[:5])