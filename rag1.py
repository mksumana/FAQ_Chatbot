!pip install langchain openai PyMuPDF
!pip install langchain-community
!pip install tiktoken
!pip install faiss-cpu
import os
import openai
import fitz
from langchain.llms import OpenAI
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.document_loaders import PyMuPDFLoader
from langchain.chains import RetrievalQA


def load_pdf(file_path):
    loader = PyMuPDFLoader('/content/health.pdf')
    documents = loader.load()
    return documents

def embed_documents(documents):
    embeddings = OpenAIEmbeddings(openai_api_key=openai.api_key)
    vectorstore = FAISS.from_documents(documents, embeddings)
    return vectorstore

def create_qa_chain(vectorstore):
    llm = OpenAI(temperature=0.7, openai_api_key=openai.api_key)
    qa_chain = RetrievalQA.from_chain_type(llm, retriever=vectorstore.as_retriever())
    return qa_chain

def generate_response(qa_chain, user_input):
    result = qa_chain.invoke(user_input)
    return result

def chat(qa_chain):
    print("healthcare chatbot('exit' to quit)")
    while True:
        user_input = input("question: ")
        if user_input== 'exit':
            break

        response = generate_response(qa_chain, user_input)
        print(f"response: {response}")

if __name__ == "__main__":
    pdf_path = "/content/health.pdf"
    documents = load_pdf(pdf_path)
    vectorstore = embed_documents(documents)
    qa_chain = create_qa_chain(vectorstore)
    chat(qa_chain)
