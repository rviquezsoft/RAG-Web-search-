import os
os.environ["USER_AGENT"] = "Mañobot/1.0"

import bs4
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = WebBaseLoader(
    web_paths=[
        "https://es.wikipedia.org/wiki/Inteligencia_artificial"
    ],
    bs_kwargs=dict(parse_only=bs4.SoupStrainer(id="bodyContent"))
)

docs = loader.load()


text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=260)
splits=text_splitter.split_documents(docs)


vectorstore=Chroma.from_documents(
    documents=splits,
    embedding=OllamaEmbeddings(model="nomic-embed-text")
)

def rag_chat(question: str):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    relevant_docs = retriever.invoke(question)

    context = "\n\n".join(doc.page_content for doc in relevant_docs)

    prompt = f"""
    Eres un asistente experto.
    Responde SOLO usando el contexto proporcionado.

    Contexto:
    {context}

    Pregunta:
    {question}

    Respuesta:
    """

    llm = OllamaLLM(model="deepseek-r1:8b")
    return llm.invoke(prompt)

respuesta=rag_chat("cuales son los tipos de inteligencia artificial?")

print(respuesta)