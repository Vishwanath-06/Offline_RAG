# 🦙 Offline RAG System (Ollama + ChromaDB)

A fully local Retrieval Augmented Generation (RAG) system that allows you to chat with your documents using offline LLMs. This project ensures privacy and zero data leakage by running entirely on your machine using **Ollama**.

## 🎥 Demo

**Watch the Demo Video Here:** *[Google Drive link](https://drive.google.com/drive/folders/1a6hcB3Sxg6W0VNddcK0SXNPqymL71eif)*

---

## 🚀 Features
- **100% Offline:** No API keys or internet required for inference.
- **Multi-Model Support:** Switch between Gemma 2, Phi-3, and Mistral.
- **Custom Knowledge Base:** Ingests your own PDFs and text files.
- **Vector Search:** Uses ChromaDB for efficient document retrieval.

---

## 🛠️ Prerequisites

Before running the Python code, you must install **Ollama** and pull the required models.

### 1. Install Ollama
Download and install Ollama from [ollama.com](https://ollama.com).

### 2. Pull Required Models
Open your terminal/command prompt and run the following commands to download the models used in this project:

```bash
# Google's lightweight model (1.6 GB)
ollama pull gemma2:2b

# Microsoft's Phi-3 (2.2 GB)
ollama pull phi3

# Mistral 7B (4.4 GB)
ollama pull mistral

```

---

## 📥 Installation

1. **Clone the repository**
```bash
git clone <https://github.com/Vishwanath-06/Offline_RAG>
cd <Offline_RAG>

```


2. **Install Python Dependencies**
```bash
pip install -r requirements.txt

```



---

## ⚙️ Setup & Usage

Since this project excludes large data files, you need to build your local database first.

### 1. Add Your Documents

Create a folder named `study_materials` in the root directory and add your PDF notes or documents there.

```bash
mkdir study_materials
# Copy your .pdf or .txt files into this folder

```

### 2. Build the Vector Database

Run the ingestion script to process your documents and save them to the local ChromaDB.

```bash
python ingest.py

```

### 3. Run the Application

Start the main application to begin chatting with your documents.

```bash
python main.py

```

*(Open `interface.html` in your browser if the script doesn't open it automatically, or follow the terminal output).*

---

## 📂 Project Structure

```text
├── chroma_db/            # (Generated) Local vector database storage
├── study_materials/      # (User Required) Place your documents here
├── v2/                   # (Ignored) Future experimental versions
├── ingest.py             # Script to process documents -> Embeddings
├── main.py               # Main application logic
├── interface.html        # User Interface
├── requirements.txt      # Python dependencies
└── README.md             # Documentation

```

## 🤝 Contributing

Feel free to open issues or submit pull requests if you have suggestions for improving the retrieval accuracy or UI.
