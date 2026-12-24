from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain.prompts import PromptTemplate
import os
import shutil
import tempfile
import time
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize FastAPI
app = FastAPI()

# Define the directory for storing the output text files
OUTPUT_DIR = "output_dir"
PERSIST_DIR = "vector_db"

# Create directories if they don't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PERSIST_DIR, exist_ok=True)

# Load environment variables for OpenAI API
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# LangChain configuration function
def process_pdf(pdf_path: str) -> str:
    # Check if a vector DB already exists, and delete it if found
    if os.path.exists(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)
        os.makedirs(PERSIST_DIR)

    # Load the PDF document
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    # Split the document into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,  
        chunk_overlap=100  
    )
    chunks = splitter.split_documents(pages)

    # Initialize embeddings and vector store
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory=PERSIST_DIR)

    # Initialize retriever and LLM
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    llm = ChatOpenAI(
        model="gpt-4",
        temperature=0.4,
        max_tokens=4000,
        openai_api_key=OPENAI_API_KEY
    )

    # Create prompt template and retrieval chain
    template = """
    Act as an experienced document reviewer. Your task is to make a report from the provided document.
    You must act as an expert not only for text reviewing but also include numbers, ratios, percentages, etc.
    Answer based on the context provided.
    context: {context}
    input: {input}
    answer:
    """
    prompt = PromptTemplate.from_template(template)
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)

    # Generate responses from the LLM
    response_1 = retrieval_chain.invoke({"input": "What are the strengths of the company."})
    time.sleep(5)

    response_2 = retrieval_chain.invoke({"input": "What are the products of the company."})
    time.sleep(5)

    response_3 = retrieval_chain.invoke({"input": "Who are the customers of the company."})
    time.sleep(5)

    response_4 = retrieval_chain.invoke({"input": "Give detailed information about where the manufacturing plant is set up."})
    time.sleep(5)

    response_5 = retrieval_chain.invoke({"input": "What are the products and services through which revenue is generated."})
    time.sleep(5)   

    response_6 = retrieval_chain.invoke({"input": "Give me a detailed report of the company’s SWOT analysis."})
    time.sleep(5)

    # Generate a unique filename by incrementing a number suffix
    base_filename = "Our_Business"
    file_number = 1

    while os.path.exists(f"{OUTPUT_DIR}/{base_filename}_{file_number}.txt"):
        file_number += 1

    filename = f"{OUTPUT_DIR}/{base_filename}_{file_number}.txt"
    
    # Save responses to a text file in the custom directory
    with open(filename, "w", encoding="utf-8") as file:
        file.write("Our Business:\n\n")

        file.write("Strength:\n")
        file.write(response_1["answer"] + "\n\n")

        file.write("Products of the company:\n")
        file.write(response_2["answer"] + "\n\n")

        file.write("Customers of the company:\n")
        file.write(response_3["answer"] + "\n\n")

        file.write("Detail of Manufacturing plant:\n")
        file.write(response_4["answer"] + "\n\n")

        file.write("Revenue Generation:\n")
        file.write(response_5["answer"] + "\n\n")

        file.write("SWOT Analysis:\n")
        file.write(response_6["answer"] + "\n\n")

    return filename  


# API
@app.post("/process-pdf/")
async def process_pdf_file(file: UploadFile = File(...)):
    try:
        # Use a temporary directory to store the uploaded PDF file
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_pdf_path = os.path.join(temp_dir, file.filename)

            # Save the uploaded PDF temporarily
            with open(temp_pdf_path, "wb") as temp_file:
                shutil.copyfileobj(file.file, temp_file)

            # Process the PDF and generate the report
            result_file_path = process_pdf(temp_pdf_path)

        # Return the generated text file as a response
        return FileResponse(result_file_path, filename=os.path.basename(result_file_path))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


#  uvicorn fast1:app --reload


