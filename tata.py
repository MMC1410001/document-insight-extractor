import streamlit as st
import os
import shutil
from tempfile import NamedTemporaryFile
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain.prompts import PromptTemplate

def clean_directory(path):
    """Remove the directory if it exists."""
    if os.path.exists(path):
        try:
            shutil.rmtree(path)
            st.write(f"Successfully deleted directory: {path}")
        except Exception as e:
            st.write(f"Error deleting directory {path}: {e}")

def load_and_split_document(pdf_path, chunk_size=20, chunk_overlap=10):
    """Load and split PDF into chunks."""
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(pages)

def create_vectorstore(chunks, persist_directory="vector_db"):
    """Create vectorstore from chunks."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return Chroma.from_documents(chunks, embeddings, collection_name="ashish", persist_directory=persist_directory)

def setup_retrieval_chain(vectorstore):
    """Set up the retrieval chain."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.4, max_tokens=200, openai_api_key=os.getenv("OPENAI_API_KEY"))
    
    prompt = PromptTemplate.from_template("""
        Act as an expert document reviewer. Report on the provided document's content.
        context: {context}
        input: {input}
        answer:
    """)
    
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, combine_docs_chain)

def query_chain(chain, query):
    """Query the retrieval chain."""
    return chain.invoke({"input": query})

def delete_files(persist_directory, tmp_pdf_path):
    """Delete the vectorstore directory and the temporary PDF file."""
    # Delete the vector_db folder
    if os.path.exists(persist_directory):
        clean_directory(persist_directory)

    # Delete the temporary PDF file
    if os.path.exists(tmp_pdf_path):
        try:
            os.remove(tmp_pdf_path)
            st.write(f"Temporary PDF file {tmp_pdf_path} removed successfully.")
        except Exception as e:
            st.write(f"Error deleting file {tmp_pdf_path}: {e}")

def main():
    st.title("PDF Document Reviewer")
    pdf_file = st.file_uploader("Upload a PDF document", type="pdf")

    if pdf_file is not None:
        # Save uploaded file temporarily
        with NamedTemporaryFile(delete=False) as tmp_pdf_file:
            tmp_pdf_file.write(pdf_file.getbuffer())
            tmp_pdf_path = tmp_pdf_file.name

        persist_directory = "vector_db"
        clean_directory(persist_directory)

        # Load and split PDF into chunks
        chunks = load_and_split_document(tmp_pdf_path)
        st.write("chunks done")

        vectorstore = create_vectorstore(chunks, persist_directory)
        st.write("vector store created")

        retrieval_chain = setup_retrieval_chain(vectorstore)

        with st.spinner('Fetching response...'):
            responses = {'strength': query_chain(retrieval_chain, "What are the strengths of the company.")}

        output_text = f"Our Business:\n\nStrength:\n{responses['strength']['answer']}\n\n"
        
        # Display download button
        download_button_clicked = st.download_button(label="Download Document", data=output_text, file_name="BUS.txt", mime="text/plain")

        # If download button is clicked
        if download_button_clicked:
            st.write("Document downloaded successfully!")

            # Delete the files (vector_db and tmp_pdf_file)
            delete_files(persist_directory, tmp_pdf_path)
            
            # Stop the session to release locks and halt execution
            st.write("Stopping session to clean up files.")
            st.stop()  # Halt the session to ensure everything is cleaned up

if __name__ == "__main__":
    main()
