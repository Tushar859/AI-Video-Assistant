# 🎬 AI Video Assistant

Turn any YouTube video or local recording into a **title, summary, action items, key decisions and open questions** — then **chat with it** using Retrieval-Augmented Generation (RAG).

Built for meetings, lectures and talks, with support for both **English** and **Hinglish** (Hindi + English) audio.

---

## ✨ Features

- **Flexible input** — YouTube links (`youtube.com`, `youtu.be`, Shorts) or local audio/video files
- **Speech-to-text**
  - English → [OpenAI Whisper](https://github.com/openai/whisper), running locally
  - Hinglish → [Sarvam AI](https://www.sarvam.ai/) speech-to-text-translate (outputs English)
- **Long-audio handling** — audio is split into 10-minute chunks for transcription, and long transcripts are summarised with a map-reduce chain
- **Meeting intelligence** — auto-generated title, bullet-point summary, action items, key decisions and open questions
- **Chat with your video** — transcript is embedded into a ChromaDB vector store and queried with a LangChain RAG chain
- **Streamlit UI** with live pipeline status, plus a CLI mode

---

## 🏗️ Architecture

```
YouTube URL / local file
        │
        ▼
 utils/audio_processor.py   yt-dlp + FFmpeg → 16 kHz mono WAV → 10-min chunks
        │
        ▼
 core/transcriber.py        Whisper (english)  |  Sarvam AI (hinglish)
        │
        ▼
     transcript ───────────────┬──────────────────────────┐
        │                      │                          │
        ▼                      ▼                          ▼
 core/summarizer.py     core/extractor.py          core/vector_store.py
 title + map-reduce     action items, decisions,   chunk → MiniLM embeddings
 summary                open questions             → ChromaDB
                                                          │
                                                          ▼
                                                   core/rag_engine.py
                                                   retriever + LLM → answers
```

All LLM calls go through a single module, `core/llm.py` (Groq via `langchain-groq`), so switching models or providers is a one-file change.

---

## 🧰 Tech Stack

| Layer | Tools |
|---|---|
| UI | Streamlit |
| Audio | yt-dlp, pydub, FFmpeg |
| Speech-to-text | OpenAI Whisper (local), Sarvam AI API |
| LLM orchestration | LangChain (LCEL) |
| LLM | Groq (`openai/gpt-oss-120b` by default) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | ChromaDB |

---

## 🚀 Getting Started

### 1. Prerequisites

- Python **3.10+** (tested on 3.12)
- **FFmpeg** installed and on your `PATH`
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - Linux: `sudo apt install ffmpeg`

### 2. Clone and install

```bash
git clone https://github.com/Tushar859/AI-Video-Assistant.git
cd AI-Video-Assistant

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r Requirements.txt
```

### 3. Configure API keys

Copy `.env.example` to `.env` and fill in your keys:

```env
GROQ_API_KEY=your_groq_key          # required — https://console.groq.com/keys
SARVAM_API_KEY=your_sarvam_key      # optional — only for Hinglish
WHISPER_MODEL=small                 # tiny | base | small | medium | large
```

### 4. Run

**Web app**

```bash
streamlit run app.py
```

Open http://localhost:8501, paste a YouTube URL or file path in the sidebar, pick a language and click **Analyse**.

**CLI**

```bash
python main.py
```

> The first run downloads the Whisper model (~460 MB for `small`) and the embedding model, so it takes longer.

---

## 📁 Project Structure

```
AI-Video-Assistant/
├── app.py                  # Streamlit UI
├── main.py                 # CLI entry point + run_pipeline()
├── test.py                 # Quick pipeline script
├── core/
│   ├── llm.py              # Shared LLM client (Groq)
│   ├── transcriber.py      # Whisper / Sarvam transcription
│   ├── summarizer.py       # Title + map-reduce summary
│   ├── extractor.py        # Action items, decisions, questions
│   ├── vector_store.py     # ChromaDB + embeddings
│   └── rag_engine.py       # RAG chain for Q&A
├── utils/
│   └── audio_processor.py  # Download, convert and chunk audio
├── Requirements.txt
└── .env.example
```

---

## ⚠️ Notes & Limitations

- Whisper runs on CPU by default; long videos can take several minutes to transcribe. A CUDA-enabled PyTorch build speeds this up significantly.
- Groq's free tier has per-minute token limits, so very long transcripts may be slowed down by rate limiting.
- Sarvam's sync API accepts ≤30 s of audio per request, so Hinglish audio is sent in 25-second pieces.

---

## 🔮 Future Improvements

- Speaker diarization (who said what)
- Export results to PDF / TXT
- Timestamps linking summary points back to the video
- Support for more Indian languages
