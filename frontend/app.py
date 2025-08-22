import streamlit as st
import requests
import os
from dotenv import load_dotenv

load_dotenv()

# Backend API URL
API_URL = os.getenv("API_URL", "http://localhost:8000")

def main():
    st.set_page_config(
        page_title="AI Chat Assistant",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 AI Chat Assistant")
    st.markdown("Upload PDF documents and ask questions about their content")
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "api_status" not in st.session_state:
        st.session_state.api_status = "unknown"
    
    # Check API status
    try:
        response = requests.get(f"{API_URL}/status")
        if response.status_code == 200:
            st.session_state.api_status = "connected"
            has_index = response.json().get("has_index", False)
            st.session_state.has_index = has_index
        else:
            st.session_state.api_status = "error"
    except requests.exceptions.RequestException:
        st.session_state.api_status = "error"
    
    # Sidebar for file upload and status
    with st.sidebar:
        st.header("📁 Document Management")
        
        # Display API status
        if st.session_state.api_status == "connected":
            st.success("✅ Backend connected")
            if st.session_state.has_index:
                st.info("📚 Documents are indexed and ready for queries")
            else:
                st.warning("📚 No documents indexed yet")
        else:
            st.error("❌ Backend not connected")
            st.info("Make sure the backend server is running on port 8000")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type="pdf",
            accept_multiple_files=True
        )
        
        if uploaded_files and st.button("Process Documents"):
            with st.spinner("Processing documents..."):
                files = [("files", (file.name, file, "application/pdf")) for file in uploaded_files]
                response = requests.post(f"{API_URL}/upload", files=files)
                
                if response.status_code == 200:
                    st.success("Documents processed successfully!")
                    st.session_state.has_index = True
                    st.rerun()
                else:
                    st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
    
    # Main chat interface
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            if message.get("sources"):
                with st.expander("View sources"):
                    for source in message["sources"]:
                        st.markdown(f"**Document:** {source['source']} (Page {source['page']})")
                        st.markdown(f"**Content:** {source['content']}")
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        if not st.session_state.has_index:
            st.warning("Please upload and process documents first.")
            st.stop()
        
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = requests.post(f"{API_URL}/query", json={"question": prompt})
                    
                    if response.status_code == 200:
                        result = response.json()
                        answer = result.get("answer", "No answer found")
                        sources = result.get("source_documents", [])
                        
                        st.markdown(answer)
                        
                        if sources:
                            with st.expander("View sources"):
                                for source in sources:
                                    st.markdown(f"**Document:** {source['source']} (Page {source['page']})")
                                    st.markdown(f"**Content:** {source['content']}")
                        
                        # Add assistant response to chat history
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": answer,
                            "sources": sources
                        })
                    else:
                        error_msg = response.json().get('detail', 'Unknown error')
                        st.error(f"Error: {error_msg}")
                except requests.exceptions.RequestException:
                    st.error("Could not connect to the backend server")

if __name__ == "__main__":
    main()