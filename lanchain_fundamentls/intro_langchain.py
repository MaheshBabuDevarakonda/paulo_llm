import getpass
import os
import sys

# Configure standard output to use UTF-8 encoding
sys.stdout.reconfigure(encoding='utf-8')

from dotenv import load_dotenv
load_dotenv()

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("Enter your OpenAI API key: ")

# pyrefly: ignore [missing-import]
from langchain.chat_models import init_chat_model
# Create the LLM instance
llm = init_chat_model(model="gpt-3.5-turbo",model_provider="openai")

response=llm.invoke("hi hello , how are you")

# pyrefly: ignore [missing-import]
from langchain_core.prompts import ChatPromptTemplate

system_templete="translate the following from english to {language}"
prompt_templete=ChatPromptTemplate.from_messages([("system",system_templete),("user","{text}")])

prompt=prompt_templete.invoke({"language":"italy","text":"hi hello , how are you"})

response=llm.invoke(prompt)
print(response.content) 
