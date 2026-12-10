# 🎬 AI Video Assistant

Turn any YouTube video or local recording into a **title, summary, action items, key decisions and open questions** — then **chat with it** using Retrieval-Augmented Generation (RAG).

Built for meetings, lectures and talks, with support for both **English** and **Hinglish** (Hindi + English) audio.

---

## ✨ Features

- **Flexible input** — YouTube links (`youtube.com`, `youtu.be`, Shorts), a local file path, or a direct file upload
- **Speech-to-text**
  - English → Whisper `large-v3` via the Groq API (seconds per video, no GPU needed), or [OpenAI Whisper](https://github.com/openai/whisper) running locally
  - Hinglish → [Sarvam AI](https://www.sarvam.ai/) speech-to-text-translate (outputs English)
- **Resilient YouTube input** — if the audio download is blocked, falls back to the video's captions
- **Long-audio handling** — audio is split into 10-minute chunks for transcription, and long transcripts are summarised with a map-reduce chain
- **Meeting intelligence** — auto-generated title, bullet-point summary, action items, key decisions and open questions
- **Chat with your video** — transcript is embedded (MiniLM via ONNX) into a per-session ChromaDB collection and queried with a LangChain RAG chain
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
 core/transcriber.py        Groq Whisper / local Whisper (english) | Sarvam AI (hinglish)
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
| Speech-to-text | Whisper large-v3 (Groq API or local), Sarvam AI API |
| LLM orchestration | LangChain (LCEL) |
| LLM | Groq (`openai/gpt-oss-120b` by default) |
| Embeddings | `all-MiniLM-L6-v2` (ONNX, via ChromaDB) |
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

pip install -r requirements.txt
```

### 3. Configure API keys

Copy `.env.example` to `.env` and fill in your keys:

```env
GROQ_API_KEY=your_groq_key          # required — https://console.groq.com/keys
SARVAM_API_KEY=your_sarvam_key      # optional — only for Hinglish
TRANSCRIBE_ENGINE=groq              # groq (default) | local
WHISPER_MODEL=small                 # local mode only: tiny | base | small | medium | large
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

> The first run downloads the small embedding model (~80 MB), so it takes a bit longer.
>
> To transcribe offline with local Whisper instead of the Groq API: `pip install openai-whisper` and set `TRANSCRIBE_ENGINE=local`.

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
├── requirements.txt        # Python dependencies
├── packages.txt            # System packages (FFmpeg) for Streamlit Cloud
└── .env.example
```

---

## ☁️ Deploy on Streamlit Community Cloud

1. Fork / push this repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create an app from the repo with `app.py` as the entry point.
3. In **Advanced settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_groq_key"
   SARVAM_API_KEY = "your_sarvam_key"
   ```
4. Deploy. `packages.txt` installs FFmpeg automatically.

---

## ⚠️ Notes & Limitations

- Local Whisper mode runs on CPU and is slow for long videos (~15 min for a 20-min talk); the default Groq API mode takes seconds.
- Audio is sent in 10-minute, 16 kHz mono chunks (~19 MB each) to stay under the Groq API's 25 MB file limit.
- On cloud hosts YouTube often blocks audio downloads. The app then retries with other yt-dlp player clients and, if still blocked, uses the video's own captions (manual or auto-generated) as the transcript. Videos without captions need to be uploaded as a file.
- Groq's free tier has per-minute token limits, so very long transcripts may be slowed down by rate limiting.
- Sarvam's sync API accepts ≤30 s of audio per request, so Hinglish audio is sent in 25-second pieces.

---

## 🔮 Future Improvements

- Speaker diarization (who said what)
- Export results to PDF / TXT
- Timestamps linking summary points back to the video
- Support for more Indian languages
