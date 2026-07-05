# pyrefly: ignore [missing-import]
import chromadb
# pyrefly: ignore [missing-import]
from chromadb.utils import embedding_functions

chroma_client=chromadb.PersistentClient(path="./db/chroma_presist.db")
# pyrefly: ignore [missing-import]
default_ef=embedding_functions.DefaultEmbeddingFunction()


collection_name="my_story"
collection=chroma_client.get_or_create_collection(name=collection_name,embedding_function=default_ef)

# define the text document
document=[
    {
        "id":"doc1",
        "text":"hello iamma"
    },
    {
        "id":"doc2",
        "text":"hi how are you"
    },
    {
        "id":"doc3",
        "text":"i am fine"
    },
]

for doc in document:
    collection.upsert(
        documents=doc["text"],
        ids=doc["id"]
    )


query="i am fine"

result=collection.query(
    query_texts=[query],
    n_results=2
)

for idx,document in enumerate(result['documents'][0]):
    print(f"Document {idx+1} , distance{result['distances'][0][idx]} {document}")

