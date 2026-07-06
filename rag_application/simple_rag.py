
import os
import csv
import pandas as pd
# pyrefly: ignore [missing-import]
import chromadb
# pyrefly: ignore [missing-import]
from chromadb.utils import embedding_functions
# pyrefly: ignore [missing-import]
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()      
api_key=os.getenv("OPENAI_API_KEY")
model_name="text-embedding-3-small"
class EmbeddingModel:
    def __init__(self,model_type="openai"):
        self.model_type=model_type
        if model_type=="openai":
            self.client=OpenAI(api_key=api_key)
            self.embedding_fn=embedding_functions.OpenAIEmbeddingFunction(
                api_key,model_name=model_name)
        elif model_type=="chroma":
            self.embedding_fn=embedding_functions.DefaultEmbeddingFunction(
                model_name)
        elif model_type=="nomic" or model_type=="ollama":
            #using nomic ollama text nomic function
            self.embedding_fn=embedding_functions.OpenAIEmbeddingFunction(
                api_key="ollama",
                api_base_url="http://localhost:11434/v1",
                model_name="nomic-embed-text")
    
class LLMModel:
    def __init__(self,model_type="openai"):
        self.model_type=model_type
        if model_type=="openai":
            self.client=OpenAI(api_key=api_key)
            self.model_name="gpt-4o" 
        else:
            self.client=OpenAI(api_key="ollama",
                api_base_url="http://localhost:11434/v1")  
            self.model_name="llama3.1"
    
    def generate_completion(self,messages):
        try:
            response=self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.0,
            )   
            return response.choices[0].message.content 
        except Exception as e:
            print(f"Error: {e}")
            return "Sorry, I'm having trouble accessing the model."

## Selection of the model
def select_model():
    print("\nselect llm model")
    print("1. openai gpt-4")
    print("2. ollama Llama2")
    while True:
        choice=input("Enter 1 or 2: ")
        if choice=="1":
            return LLMModel("openai")
        elif choice=="2":
            return LLMModel("ollama")
        else:
            print("Invalid choice. Please try again.")  

## select the embedding model
def select_embedding_model():
    print("select embedding model")
    print("1. openai text-embedding-3-small")
    print("2. ollama nomic-embed-text")
    while True:
        choice=input("Enter 1 or 2: ")
        if choice=="1":
            return EmbeddingModel("openai")
        elif choice=="2":
            return EmbeddingModel("ollama")
        else:
            print("Invalid choice. Please try again.")  


def genarate_csv():
    facts=[
        {
            "id":1,
            "fact":"Mount everest is the highest mountain in the world."
        },
        {
            "id":2,
            "fact":"Mount everest is the highest mountain in the world."
        },
        {
            "id":3,
            "fact":"my name is mahesh , i am talented one in this room."
        },
        {
            "id":4,
            "fact":"i am very confident in myself."
        },
        {
            "id":5,
            "fact":"i can do it anyhow."
        }
        
    ] 
    
    with open("space_facts.csv","w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=["id","fact"])
        writer.writeheader()
        writer.writerows(facts)
    print(f" CSV file created at space_facts.csv")
    
def load_csv():
    df=pd.read_csv("space_facts.csv")
    documents=df["fact"].tolist()
    for doc in documents:
        print(f"- {doc}")
    return documents

def setup_chromadb(documents,embedding_model):
    client=chromadb.Client()
    
    try:
        client.delete_collection(name="space_facts")
    except:
        pass
    collection=client.create_collection(
        name="space_facts",
        embedding_function=embedding_model.embedding_fn
    )
    collection.add(documents=documents,ids=["doc"+str(i) for i in range(len(documents))])
    return collection
def find_related_chunks(query,collection,top_k=2):
    results=collection.query(query_texts=[query],n_results=top_k)
    print("\n related chunks found: ")
    for i,doc in enumerate(results["documents"][0]):
        print(f"{i+1}: {doc}")
    docs = results["documents"][0] if results["documents"] else []
    metadatas = results["metadatas"][0] if (results.get("metadatas") and results["metadatas"]) else None
    if not metadatas:
        metadatas = [{}] * len(docs)
    else:
        metadatas = [m if m is not None else {} for m in metadatas]
        
    return list(zip(docs, metadatas))
def augment_prompt(query,context):
    context_str="\n\n".join([f"id: {meta.get('id','')}  \n {doc}" for doc,meta in context])
    return f"""Context:\n{context_str}\n\nQuestion: {query}\nAnswer: """    

def retrieve_context(query, collection):
    return find_related_chunks(query, collection)

def generate_response(query, context, llm):
    prompt = augment_prompt(query, context)
    messages = [{"role": "user", "content": prompt}]
    return llm.generate_completion(messages)

def rag_pipeline():
    #generate csv
    genarate_csv()
    #load csv
    documents=load_csv()
    #select embedding model
    embedding_model=select_embedding_model()
    #select llm model
    llm=select_model()
    #setup chromadb
    client=setup_chromadb(documents,embedding_model)
    #retrieve context
    query=input("Ask a question: ")
    context=retrieve_context(query,client)
    #generate response
    response=generate_response(query,context,llm)
    print("\nResponse: ",response)

if __name__=="__main__":
    rag_pipeline()