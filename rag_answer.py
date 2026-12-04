import chromadb
import ollama

# Step 1: Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="enterprise_documents"
)

# Step 2: Get question
question = input("Ask your company question: ")

# Step 3: Convert question into embedding
response = ollama.embeddings(
    model="nomic-embed-text",
    prompt=question
)

query_embedding = response["embedding"]

# Step 4: Retrieve relevant documents
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2
)

documents = results["documents"][0]

if not documents:
    print("No relevant documents found.")
else:
    # Step 5: Prepare context
    context = "\n".join(documents)

    # Step 6: Generate AI answer
    prompt = f"""
    You are an Enterprise Knowledge Assistant.

    Answer the question using only the context below.

    If the answer is not available in the context,
    say: "This information is not available in the documents."

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    answer = ollama.generate(
        model="llama3.2:3b",
        prompt=prompt
    )

    print("\nAI Answer:")
    print(answer["response"])

    print("\nSources:")
    for document in documents:
        print("-", document)