# pyrefly: ignore [missing-import]
from chromadb.utils import embedding_functions

default_ef=embedding_functions.DefaultEmbeddingFunction()

name="mahesh"
emb=default_ef([name])
print(emb)
