# pyrefly: ignore [missing-import]
import chromadb
import os
from dotenv import load_dotenv
load_dotenv()
# pyrefly: ignore [missing-import]
from openai import OpenAI
# pyrefly: ignore [missing-import]
from chromadb.utils import embedding_functions

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Define embedding functions
default_ef = embedding_functions.DefaultEmbeddingFunction()
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"),
    model_name="text-embedding-3-small"
)

# Connect to ChromaDB
croma_client = chromadb.PersistentClient(path="./db/chroma_presist.db")
collection = croma_client.get_or_create_collection(
    name="my_story",
    embedding_function=openai_ef
)

# Define documents
document = [
    {"id": "doc1", "text": "hello , world"},
    {"id": "doc2", "text": "hi , earth"},
    {"id": "doc3", "text": "how are you"},
]

# Bulk upsert documents (documents and ids must be lists)
collection.upsert(
    documents=[doc["text"] for doc in document],
    ids=[doc["id"] for doc in document]
)

# Query collection
query_text = "hi , mahesh"
results = collection.query(
    query_texts=[query_text],
    n_results=2
)

# Print results
for idx, doc_text in enumerate(results['documents'][0]):
    print(f"Document {idx+1}, distance {results['distances'][0][idx]}: {doc_text}")

# Get raw embedding using OpenAI client directly
response = client.embeddings.create(
    input=query_text,
    model="text-embedding-3-small"
)

embedding_vector = response.data[0].embedding
print(f"\nRaw embedding vector length: {len(embedding_vector)}")
