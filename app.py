# pyrefly: ignore [missing-import]
import chroma_emb
# pyrefly: ignore [missing-import]
import chromadb
chroma_client=chromadb.Client() 
# pyrefly: ignore [missing-import]
from chromadb.utils import embedding_functions

default_ef=embedding_functions.DefaultEmbeddingFunction()



collection_name="test_colletion"
collection=chroma_client.get_or_create_collection(name=collection_name,embedding_function=default_ef)

documents=[
    {"id":"doc1","text":"hello , world"},
    {"id":"doc2","text":"hi , earth"},
    {"id":"doc3","text":"how are you"},
]

for i in documents:
    collection.upsert(
        documents=i["text"],
        ids=i["id"],
    )

query="hello , world"

results=collection.query(
    query_texts=[query],
    n_results=2
)

for idx,document in enumerate(results['documents'][0]):
    print(f"Document {idx+1} , distance{results['distances'][0][idx]} {document}")
    

