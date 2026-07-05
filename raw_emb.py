# pyrefly: ignore [missing-import]
import collections
import chromadb
import os
from dotenv import load_dotenv
load_dotenv()
# pyrefly: ignore [missing-import]
from openai import OpenAI
client=OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
default_ef=embedding_functions.DefaultEmbeddingFunction()
openai_ef=embedding_functions.OpenAIEmbeddingFunction(api_key=os.getenv("OPENAI_API_KEY"))
api_key=os.getenv("OPENAI_API_KEY"),model="text-embedding-3-small"
croma_client=chroamab.PersistentClient("./db/chroma_presist.db")
collection=croma_client.get_or_create_collection(name="my_story",embedding_function=openai_ef)

document=[
    {"id":"doc1","text":"hello , world"},
    {"id":"doc2","text":"hi , earth"},
    {"id":"doc3","text":"how are you"},
]

for i in documents:
    collection.upsert(
        documents=i["text"],
        ids=i["id"],
    )
query_text="hi , mahesh"
results=collection.query(
    query_texts=[query_text],
    n_results=2
)   


for idx,document in enumerate(results['documents'][0]):
    print(f"Document {idx+1} , distance{results['distances'][0][idx]} {document}")

response = client.embeddings.create(
    input=query_text,
    model="text-embedding-3-small"
)

# Extract the resulting vector


