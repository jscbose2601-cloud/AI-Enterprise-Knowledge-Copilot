import chromadb
import ollama
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="enterprise_documents")
# get quetion from user
question = input("ask your company question:")
response = ollama.embeddings(
    model="nomic-embed-text",
    prompt=question
)
query_embedding = response["embedding"]
results = collection.query(
    query_embeddings =[query_embedding],
    n_results=2
)
print("\nrelevant documents:")
for document in results["documents"][0]:
    print("-",document)