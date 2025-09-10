import streamlit as st
import tempfile
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain.chains import RetrievalQA
from langchain.schema import Document

st.title("Local PDF Q&A (Ollama RAG)")
uploaded_file = st.file_uploader("Upload any PDF file", type="pdf")
question = st.text_input("Ask a question about the uploaded PDF:")

if uploaded_file is not None and "qa_chain" not in st.session_state:
    try:
        temp_path = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf").name
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())

        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        # Flatten and convert all items to Document instances
        flat_docs = []
        for d in docs:
            if isinstance(d, list):
                flat_docs.extend(d)
            elif isinstance(d, tuple):
                text, meta = d
                flat_docs.append(Document(page_content=text, metadata=meta))
            elif isinstance(d, Document):
                flat_docs.append(d)
        docs = flat_docs

        st.write(f"Loaded {len(docs)} pages from PDF.")  # Debug

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = splitter.split_documents(docs)
        st.write(f"Created {len(chunks)} text chunks.")  # Debug
        if chunks:
            st.write("Sample chunk:", chunks[0].page_content[:300])  # Debug

        embeddings = OllamaEmbeddings(model="mxbai-embed-large")
        vector_store = Chroma.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever()

        try:
            retriever_docs = retriever.invoke("test")
            st.write(f"Retriever found {len(retriever_docs)} relevant docs.")  # Debug
        except Exception as e:
            st.error(f"Retriever error: {e}")

        llm = OllamaLLM(model="llama3.2")

        # Test LLM invocation with a simple input string
        test_response = llm.invoke("Say hello")
        st.write("Direct LLM test response:", test_response)

        qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)
        st.session_state.qa_chain = qa_chain

    except Exception as e:
        st.error(f"Error loading or indexing PDF: {e}")

if question and "qa_chain" in st.session_state:
    try:
        # Use string input when invoking QA chain
        result = st.session_state.qa_chain.invoke(question)
        st.write("Raw result from QA chain:", result)  # Debug full result
        st.markdown(f"**Answer:** {result.get('result', 'No answer generated.')}")
        for doc in result.get("source_documents", []):
            st.markdown(f"> {doc.page_content}")
    except Exception as e:
        st.error(f"Error during question answering: {e}")
