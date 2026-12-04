import chromadb
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("my_collection")
print("chromadb connected successfully")
print("collection:",collection)
print("documents:",collection.count())
