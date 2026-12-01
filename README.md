# 🎥 YouTube RAG Chatbot

## Introduction

This is my first **RAG (Retrieval-Augmented Generation)** project: a command-line chatbot that lets you ask questions about any YouTube video.

You provide a YouTube URL, the app fetches the video's transcript, stores it in a vector database, and then answers your questions using only the relevant parts of that transcript. Chat history is saved to a file, so the conversation continues across sessions.

## ✨ Features

- YouTube video URL input with validation
- Automatic transcript extraction (English captions)
- Text chunking with overlap
- Embedding generation using Gemini embeddings
- Vector storage in ChromaDB (persisted to disk)
- Semantic retrieval using **MMR** (Maximum Marginal Relevance)
- AI-powered question answering using Gemini
- Chat history viewing and clearing
- Persistent chat history stored in a TXT file
- Skips re-processing if the video is already in the database

## 🛠️ Tech Stack

| Technology | Purpose |
| --- | --- |
| Python | Core language |
| LangChain | RAG pipeline, prompts, and retrieval |
| Gemini API | Embeddings and answer generation |
| ChromaDB | Vector database |
| Pydantic | URL validation |
| YouTube Transcript API | Transcript extraction |

## 📁 Project Structure

```text
YouTube Video Summarizer and RAG Based Chatbot/
├── model.py          # Main app: RAG pipeline and chat loop
├── video.py          # Extracts the video ID from a YouTube URL
├── requirement.txt   # Project dependencies
└── .gitignore
```

> `chroma_db/` and `chat_history.txt` are generated automatically when the app runs and are ignored by Git.

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/your-username/youtube-rag-chatbot.git
cd youtube-rag-chatbot
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

macOS / Linux:

```bash
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirement.txt
```

**4. Configure the API key**

Create a `.env` file in the project root and add your Gemini API key:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

You can get a key from [Google AI Studio](https://aistudio.google.com/app/apikey).

## ▶️ Run the Project

```bash
python model.py
```

Paste a YouTube video URL when prompted, then start asking questions about the video.

## 💬 Chat Commands

| Command | Action |
| --- | --- |
| `v` | View chat history |
| `c` | Clear chat history |
| `exit` | Exit the chatbot |

## 🚀 Future Improvements

- Support transcripts in multiple languages
- Summarize the whole video before chatting
- Add a web interface (Streamlit or Gradio)
- Allow multiple videos in a single knowledge base
- Show source chunks with each answer

---

Built as a learning project to understand RAG, vector databases, and LangChain.
