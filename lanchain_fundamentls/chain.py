# pyrefly: ignore [missing-import]
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# define a prompt template
prompt = ChatPromptTemplate.from_template("tell me a joke about {topic}")

model = ChatOpenAI(model="gpt-3.5-turbo")

chain = prompt | model | StrOutputParser()

print(chain.invoke({"topic": "cricket"}))