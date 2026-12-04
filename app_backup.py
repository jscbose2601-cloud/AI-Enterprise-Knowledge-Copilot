import streamlit as st
from pypdf import PdfReader
import chromadb
import ollama
import hashlib
from io import BytesIO

# Page configuration
st.set_page_config(
    page_title="AI Knowledge Copilot",
    page_icon="🤖",
    layout="wide"
)

# Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="enterprise_documents"
)

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    task_mode = st.selectbox(
        "choose ai task",
        [
            "Ask & cite sources",
            "Executive Summary",
            "Action Items"
        ]
    )

    model_name = st.text_input(
        "Ollama Model",
        value="llama3.2:3b"
    )

    embedding_model = "nomic-embed-text"

# Main title
st.title("🤖 AI Enterprise Knowledge Copilot")
st.write("Upload company documents and ask questions!")

def generate_summary(text,model_name):
    prompt = f"""summaraize the following company documents
    in simple and clear bullet points:
    {text}"""
    response = ollama.generate(
        model = model_name,
        prompt = prompt
    )
    return response["response"]
# Extract and split document text
def extract_chunks(files, chunk_size=800, overlap=150):

    chunks = []

    for file in files:

        text = ""

        if file.name.lower().endswith(".pdf"):

            pdf = PdfReader(BytesIO(file.getvalue()))

            for page in pdf.pages:
                text += page.extract_text() or ""

        elif file.name.lower().endswith(".txt"):

            text = file.getvalue().decode(
                "utf-8",
                errors="replace"
            )

        text = text.replace("\n", " ")

        step = chunk_size - overlap

        for i in range(0, len(text), step):

            chunk = text[i:i + chunk_size]

            if chunk.strip():
                chunks.append({
                    "text": chunk,
                    "source": file.name
                })

    return chunks


# Document upload
uploaded_files = st.file_uploader(
    "📂 Upload PDF or TXT documents",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

# Process documents
if st.button("📥 Process Documents"):

    if uploaded_files:

        with st.spinner("Processing documents..."):

            chunks = extract_chunks(uploaded_files)

            if not chunks:
                st.warning("No readable text found.")
            else:

                ids = []
                documents = []
                embeddings = []
                metadatas = []

                for i, chunk in enumerate(chunks):

                    response = ollama.embeddings(
                        model=embedding_model,
                        prompt=chunk["text"]
                    )

                    embedding = response["embedding"]

                    unique_id = hashlib.sha256(
                        f'{chunk["source"]}_{i}_{chunk["text"]}'.encode()
                    ).hexdigest()

                    ids.append(unique_id)
                    documents.append(chunk["text"])
                    embeddings.append(embedding)
                    metadatas.append({
                        "source": chunk["source"]
                    })

                collection.upsert(
                    ids=ids,
                    documents=documents,
                    embeddings=embeddings,
                    metadatas=metadatas
                )

                st.success("Documents stored successfully!")

                st.write("Total chunks:", len(chunks))
                st.write("Stored documents:", collection.count())

                st.subheader("First Chunk Preview")
                st.write(chunks[0]["text"])

# Ask questions
st.divider()

st.subheader("💬 Ask Your Company Documents")

question = st.text_input("Enter your question")

if st.button("🔍 Get Answer"):

    if not question.strip():

        st.warning("Please enter a question.")

    elif collection.count() == 0:

        st.warning("Please upload and process documents first.")

    else:

        with st.spinner("Searching documents and generating answer..."):

            # Convert question into embedding
            response = ollama.embeddings(
                model=embedding_model,
                prompt=question
            )

            query_embedding = response["embedding"]

            # Retrieve relevant documents
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=min(3, collection.count())
            )

            documents = results["documents"][0]
            metadatas = results["metadatas"][0]

            context = "\n\n".join(documents)

            # Generate AI answer
            prompt = f"""
You are an Enterprise Knowledge Assistant.

Answer the question using only the provided documents.

If the answer is not available, say:
"This information is not available in the uploaded documents."

Documents:
{context}

Question:
{question}

Answer:
"""

            answer = ollama.generate(
                model=model_name,
                prompt=prompt
            )

        st.subheader("🤖 AI Answer")
        st.write(answer["response"])

        st.subheader("📚 Sources")

        for metadata in metadatas:
            st.write("- ", metadata["source"])

st.divider()

st.caption("Powered by Python | Streamlit | Ollama | ChromaDB | RAG")
if task_mode == "Executive Summary":

    if st.button("📝 Generate Executive Summary"):

        results = collection.get(
            include=["documents"]
        )

        documents = results.get("documents", [])

        if not documents:
            st.warning("Please process documents first.")

        else:
            combined_text = "\n\n".join(documents)

            with st.spinner("Generating summary..."):

                summary = generate_summary(
                    combined_text,
                    model_name
                )

            st.subheader("📋 Executive Summary")
            st.markdown(summary)



def generate_action_items(text, model_name):

    prompt = f"""
    Analyze the following company documents.

    Extract:
    1. Important action items
    2. Responsible person, if mentioned
    3. Deadline, if mentioned
    4. Required follow-up

    Do not invent missing information.
    If information is unavailable, mention "Not specified".

    Present the result as clear bullet points.

    Documents:
    {text}
    """

    response = ollama.generate(
        model=model_name,
        prompt=prompt
    )

    return response["response"] 

if task_mode == "Action Items":

    if st.button("📌 Generate Action Items"):

        results = collection.get(
            include=["documents"]
        )

        documents = results.get("documents", [])

        if not documents:
            st.warning("Please process documents first.")

        else:
            combined_text = "\n\n".join(documents)

            with st.spinner("Extracting action items..."):

                actions = generate_action_items(
                    combined_text,
                    model_name
                )

            st.subheader("📌 Action Items")
            st.markdown(actions)           