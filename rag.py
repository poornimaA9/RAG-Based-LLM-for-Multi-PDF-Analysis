import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
import time  # Import the time module
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    st.error("GOOGLE_API_KEY environment variable not set. Please create a .env file and add it.")
    st.stop()
genai.configure(api_key=api_key)


def get_pdf_text(pdf_docs):
    """Extracts text from a list of uploaded PDF files."""
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            extracted_text = page.extract_text()
            if extracted_text:
                text += extracted_text
    return text

def get_text_chunks(text):
    """Splits the text into smaller chunks for processing."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    chunks = text_splitter.split_text(text)
    return chunks

def get_vector_store(text_chunks):
    """
    Creates and saves a FAISS vector store from text chunks with rate limiting.
    
    This function processes chunks in batches to avoid hitting API rate limits.
    """
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    
    if not text_chunks:
        st.warning("No text found in PDF files. Cannot create vector store.")
        return

    # --- Batch processing logic ---
    batch_size = 100 # Process 100 chunks at a time
    vector_store = None
    
    for i in range(0, len(text_chunks), batch_size):
        batch = text_chunks[i:i + batch_size]
        st.write(f"Processing batch {i//batch_size + 1}...") # Show progress
        
        try:
            if vector_store is None:
                # Create the vector store with the first batch
                vector_store = FAISS.from_texts(batch, embedding=embeddings)
            else:
                # Add subsequent batches to the existing store
                vector_store.add_texts(batch)
            
            # Add a delay to respect the API's rate limit
            time.sleep(1) # Sleep for 1 second between batches
            
        except Exception as e:
            st.error(f"An error occurred during embedding: {e}")
            st.warning("The process was interrupted. Please try again with fewer or smaller files.")
            return

    if vector_store:
        vector_store.save_local("faiss_index")
        st.success("Vector store created successfully!")
    else:
        st.error("Failed to create vector store.")


def get_conversational_chain():
    """Creates a conversational QA chain with a specific prompt."""
    prompt_template = """
    Answer the question as detailed as possible from the provided context. 
    Make sure to provide all the details. If the answer is not in the provided context,
    just say, "The answer is not available in the context." Do not provide a wrong answer.\n\n
    Context:\n{context}\n
    Question:\n{question}\n
    Answer:
    """
    model = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    return chain

def user_input(user_question):
    """Handles user input, performs similarity search, and displays the response."""
    # Use a more modern and recommended embedding model
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    
    # Load the vector store
    try:
        # The 'allow_dangerous_deserialization' argument is removed to maintain
        # compatibility with older versions of the langchain library.
        new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    except RuntimeError as e:
        st.error(f"Failed to load the vector store. Have you processed the PDF files? Error: {e}")
        return

    docs = new_db.similarity_search(user_question)
    chain = get_conversational_chain()
    
    response = chain(
        {"input_documents": docs, "question": user_question},
        return_only_outputs=True
    )
    
    st.write("Reply: ", response["output_text"])


def main():
    """Main function to run the Streamlit app."""
    st.set_page_config(page_title="Chat with Multiple PDFs", layout="wide")
    st.header("Interactive RAG-based LLM for Multi-PDF Document Analysis", divider='rainbow')

    user_question = st.text_input("Ask a Question from the PDF Files")

    if user_question:
        user_input(user_question)

    with st.sidebar:
        st.title("Menu")
        st.markdown("---")
        pdf_docs = st.file_uploader("Upload your PDF Files and Click 'Submit & Process'", accept_multiple_files=True)
        
        if st.button("Submit & Process"):
            if pdf_docs:
                with st.spinner("Processing... This may take a while for large files."):
                    raw_text = get_pdf_text(pdf_docs)
                    if raw_text:
                        text_chunks = get_text_chunks(raw_text)
                        get_vector_store(text_chunks)
                    else:
                        st.warning("Could not extract any text from the uploaded PDF files.")
            else:
                st.warning("Please upload at least one PDF file.")

if __name__ == "__main__":
    main()

