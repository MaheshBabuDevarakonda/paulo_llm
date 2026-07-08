# pyrefly: ignore [missing-import]
from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    PyPDFLoader,
    CSVLoader,
    JSONLoader
)

dir_loader = DirectoryLoader("./data/", glob="**/*.txt", loader_cls=TextLoader)
dir_documents = dir_loader.load()
print(dir_documents)    

