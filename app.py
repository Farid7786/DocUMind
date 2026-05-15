import os
import gradio as gr
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
import tempfile

# ── Configuration ──────────────────────────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "your_groq_api_key_here")
EMBED_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL    = "llama3-8b-8192"   # free on Groq

# ── Global state ───────────────────────────────────────────────────────────────
vectorstore = None
qa_chain    = None

# ── Core RAG functions ─────────────────────────────────────────────────────────

def build_vectorstore(docs):
    splitter   = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks     = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return FAISS.from_documents(chunks, embeddings)

def load_document(file_obj):
    global vectorstore, qa_chain
    if file_obj is None:
        return "⚠️ Please upload a file."
    ext = os.path.splitext(file_obj.name)[-1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(file_obj.read())
        tmp_path = tmp.name
    if ext == ".pdf":
        loader = PyPDFLoader(tmp_path)
    else:
        loader = TextLoader(tmp_path)
    docs = loader.load()
    vectorstore = build_vectorstore(docs)
    llm = ChatGroq(api_key=GROQ_API_KEY, model_name=LLM_MODEL, temperature=0)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=False,
    )
    os.unlink(tmp_path)
    return f"✅ Document loaded! ({len(docs)} page(s)) — Ask me anything about it."

def answer_question(question, history):
    if qa_chain is None:
        return history + [{"role": "assistant", "content": "⚠️ Please upload a document first."}]
    if not question.strip():
        return history
    result   = qa_chain.invoke({"query": question})
    answer   = result.get("result", "Sorry, I couldn't find an answer.")
    history  = history or []
    history += [{"role": "user",      "content": question}]
    history += [{"role": "assistant", "content": answer}]
    return history

# ── Gradio UI ──────────────────────────────────────────────────────────────────

CSS = """
body { font-family: 'Segoe UI', sans-serif; }
#title { text-align: center; margin-bottom: 8px; }
#subtitle { text-align: center; color: #6b7280; margin-bottom: 20px; }
"""

with gr.Blocks(css=CSS, title="DocuMind – RAG Q&A") as demo:
    gr.Markdown("# 🧠 DocuMind – RAG-Powered Document Q&A", elem_id="title")
    gr.Markdown(
        "Upload any **PDF or TXT** document and ask questions. "
        "Powered by **LangChain · FAISS · Groq LLaMA 3**.",
        elem_id="subtitle",
    )

    with gr.Row():
        with gr.Column(scale=1):
            file_input  = gr.File(label="📄 Upload Document (PDF / TXT)", file_types=[".pdf", ".txt"])
            upload_btn  = gr.Button("⚡ Process Document", variant="primary")
            status_box  = gr.Textbox(label="Status", interactive=False)
            gr.Markdown("### 💡 Try asking:")
            gr.Markdown(
                "- *Summarize this document*\n"
                "- *What are the key points?*\n"
                "- *Explain [topic] in simple terms*"
            )

        with gr.Column(scale=2):
            chatbot  = gr.Chatbot(label="Chat", type="messages", height=420)
            with gr.Row():
                msg_box  = gr.Textbox(placeholder="Ask a question about your document…", scale=4, show_label=False)
                send_btn = gr.Button("Send", variant="primary", scale=1)

    # ── Event wiring ──────────────────────────────────────────────────────────
    upload_btn.click(fn=load_document, inputs=file_input, outputs=status_box)
    send_btn.click(fn=answer_question, inputs=[msg_box, chatbot], outputs=chatbot).then(
        fn=lambda: "", outputs=msg_box
    )
    msg_box.submit(fn=answer_question, inputs=[msg_box, chatbot], outputs=chatbot).then(
        fn=lambda: "", outputs=msg_box
    )

if __name__ == "__main__":
    demo.launch()
