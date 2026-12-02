from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever


model =OllamaLLM(model="qwen3:4b-instruct")

template = """
  You are a expert in answering question about hotels

  Here are some relevant reviews : {reviews}

  Here is the quesion to answer : {question}
"""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model

while True:
  print("\n\n----------------------------------")
  question = input("Ask something(q to quit): ")
  print("\n\n")
  if question == "q":
    break

  reviews = retriever.invoke(question)

  result = chain.invoke({"reviews":reviews,"question":question})

  print(result)

