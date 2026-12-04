import chromadb
import ollama
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="enterprise_documents")
# sample company documents
documents = ["employee must apply for leave before taking leave",
             "office working hours are from 9 am to 5pm.",
             "employee can contact hr for salary quries."]
# convert documents into embeddings
for i,document in enumerate(documents):
    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=document
    )
    embedding = response["embedding"]
    # store in chromadb
    collection.upsert(
        ids=[f"document_{i}"],
        embeddings=[embedding],
        documents=[document]
    )
    print("documents stored successfully!")
    print("total documents:",collection.count())