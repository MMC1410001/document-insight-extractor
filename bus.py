# trial

import streamlit as st
import shutil
import time
from tempfile import NamedTemporaryFile
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain.prompts import PromptTemplate
import os

__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

load_dotenv()

def clean_vectorstore_directory(persist_directory):
    """Remove the existing vectorstore directory if it exists."""
    #chroma_client = PersistentClient(path=".chroma")
    vectorstore = Chroma(collection_name="ashish",persist_directory=persist_directory)
    vectorstore.delete_collection()

                    
                 
# Check if chroma.sqlite3 is in sys.modules


    #Chroma
    #if os.path.exists(persist_directory):
       # shutil.rmtree(persist_directory)                                                

def load_and_split_document(pdf_path, chunk_size=500, chunk_overlap=100):
    """Load the PDF document and split it into chunks."""
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(pages)
    return chunks

def create_vectorstore(chunks, persist_directory="vector_db"):
    """Create a vectorstore from document chunks."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(chunks, embeddings, collection_name="ashish", persist_directory=persist_directory)
    return vectorstore

def setup_retrieval_chain(vectorstore):
    """Set up the retrieval chain with the LLM and prompt template."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.4,
        max_tokens=4000,
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )

    template = """
    Act as an experienced document reviewer. Your task is to make a report from the provided document.You must act as an expert not only for text reviewing but also include numbers, ratios, percentages, etc.
    Answer based on the context provided. 
    context: {context}
    input: {input}
    answer:
    """
    
    prompt = PromptTemplate.from_template(template)
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)
    
    return retrieval_chain

def query_chain(chain, query, delay=5):
    """Invoke the chain with a query and optional delay."""
    response = chain.invoke({"input": query})
    time.sleep(delay)
    return response

def create_response_text(responses):
    """Generate the response text to be saved in a file."""
    output_text = "Our Business:\n\n"

    output_text += "Strength:\n"
    output_text += responses['strength']["answer"] + "\n\n"

    # output_text += "Products of the company:\n"
    # output_text += responses['products']["answer"] + "\n\n"

    # output_text += "Customers of the company:\n"
    # output_text += responses['customers']["answer"] + "\n\n"

    # output_text += "Detail of Manufacturing plant:\n"
    # output_text += responses['manufacturing']["answer"] + "\n\n"

    # output_text += "Revenue Generation:\n"
    # output_text += responses['revenue']["answer"] + "\n\n"

    # output_text += "SWOT Analysis:\n"
    # output_text += responses['swot']["answer"] + "\n\n"

    return output_text

def main():
    st.title("PDF Document Reviewer")

    pdf_file = st.file_uploader("Upload a PDF document", type="pdf")

    if pdf_file is not None:
        st.write("PDF uploaded successfully!")

        # Save Uploaded file temporarily
        with NamedTemporaryFile(delete=False) as tmp_pdf_file:
            tmp_pdf_file.write(pdf_file.getbuffer())
            tmp_pdf_path = tmp_pdf_file.name
            
       
        # If exists vector_db delete and make new one
        persist_directory = "vector_db"
        clean_vectorstore_directory(persist_directory)

        chunks = load_and_split_document(tmp_pdf_path)
        st.write("Document split into chunks successfully!")

        vectorstore = create_vectorstore(chunks, persist_directory)
        st.write("Vector store created successfully!")

        retrieval_chain = setup_retrieval_chain(vectorstore)
        st.write("Fetching response...")

        # Prompts
        responses = {
                'strength': query_chain(retrieval_chain, "What are the strengths of the company."),
                # 'products': query_chain(retrieval_chain, "What are the products of the company."),
                # 'customers': query_chain(retrieval_chain, "Who are the customers of the company."),
                # 'manufacturing': query_chain(retrieval_chain, "Give detailed information about where the manufacturing plant is set up."),
                # 'revenue': query_chain(retrieval_chain, "What are the products and services through which revenue is generated."),
                # 'swot': query_chain(retrieval_chain, "Give me a detailed report of the company’s SWOT analysis, detailing its strengths, weaknesses, opportunities, and threats as outlined in the document.")
            }
        st.write("Response fetched successfully!")

        output_text = create_response_text(responses)

        # If exists vector_db delete and make new one
        persist_directory = "vector_db"
        clean_vectorstore_directory(persist_directory)

        # Button to download
        st.download_button(
            label="Download Document",
            data=output_text,
            file_name="BUS.txt",
            mime="text/plain"
        )
        

        # Remove pdf file
        os.remove(tmp_pdf_path)

        persist_directory = "vector_db"
        clean_vectorstore_directory(persist_directory)
        

        db_file = 'vector_db/chroma.sqlite3'
        if os.path.exists(db_file):
            os.remove(db_file)

if __name__ == "__main__":
    main()


