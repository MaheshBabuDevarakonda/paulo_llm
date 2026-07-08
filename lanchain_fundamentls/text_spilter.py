from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
text_loader=TextLoader("./doc/dream.txt")
documents=text_loader.load()


#splitting the documents into chunks
text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    length_function=len
)
splits=text_splitter.split_documents(documents)

for i,split in enumerate(splits):
    print(f"split {i+1}")
    print(split)
    print()
