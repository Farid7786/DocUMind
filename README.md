# 🧠 DocuMind — RAG-Powered Document Q&A

A production-ready **Retrieval-Augmented Generation (RAG)** application that lets you upload any PDF or TXT document and ask questions about it using natural language.

**Tech Stack:** Python · LangChain · FAISS · HuggingFace Embeddings · Groq LLaMA 3 · Gradio

---

## 🏗️ Architecture

```
User uploads PDF/TXT
        ↓
Document Loader (LangChain)
        ↓
Text Splitter → Chunks (500 tokens, 50 overlap)
        ↓
HuggingFace Embeddings (all-MiniLM-L6-v2)
        ↓
FAISS Vector Store (local, in-memory)
        ↓
User asks a question
        ↓
Semantic Search → Top-3 relevant chunks retrieved
        ↓
Groq LLaMA 3 (LLM) generates answer from context
        ↓
Answer displayed in Gradio chat UI
```

---

## ⚙️ Local Setup

### 1. Clone / Download the project
```bash
git clone https://github.com/YOUR_USERNAME/documind-rag.git
cd documind-rag
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Get a FREE Groq API Key
- Go to https://console.groq.com
- Sign up → Create API Key (it's free)
- Copy the key

### 5. Set your API key
```bash
# Mac/Linux
export GROQ_API_KEY="your_key_here"

# Windows CMD
set GROQ_API_KEY=your_key_here
```

### 6. Run the app
```bash
python app.py
```
Open http://localhost:7860 in your browser.

---

## 🚀 Deploy Live on Hugging Face Spaces (FREE)

### Step 1 — Create a Hugging Face account
- Go to https://huggingface.co and sign up (free)

### Step 2 — Create a new Space
- Click your profile → **New Space**
- Name: `documind-rag`
- SDK: **Gradio**
- Visibility: Public
- Click **Create Space**

### Step 3 — Upload your files
Upload these two files to the Space:
- `app.py`
- `requirements.txt`

### Step 4 — Add your secret API key
- Go to Space **Settings → Secrets**
- Click **New Secret**
- Name: `GROQ_API_KEY`
- Value: your Groq API key
- Save

### Step 5 — Done! 🎉
Your app will build automatically and go live at:
`https://huggingface.co/spaces/YOUR_USERNAME/documind-rag`

---

## 💡 How to Use

1. Upload a PDF or TXT file
2. Click **Process Document**
3. Wait for the ✅ confirmation
4. Type any question in the chat box
5. Get instant AI-powered answers!

---

## 📁 Project Structure

```
documind-rag/
├── app.py              # Main application
├── requirements.txt    # Dependencies
└── README.md           # This file
```

---

## 🔑 Key Concepts Used

| Concept | Implementation |
|---|---|
| Document Loading | LangChain PyPDFLoader / TextLoader |
| Chunking | RecursiveCharacterTextSplitter |
| Embeddings | HuggingFace all-MiniLM-L6-v2 |
| Vector Store | FAISS (Facebook AI Similarity Search) |
| LLM | Groq LLaMA 3 (8B) |
| UI | Gradio Blocks |
| RAG Chain | LangChain RetrievalQA |
