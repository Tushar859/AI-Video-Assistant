import json
import os
import re

import yt_dlp
from pydub import AudioSegment

DOWNLOAD_DIR = 'downloades'
os.makedirs(DOWNLOAD_DIR,exist_ok = True)

# YouTube often blocks audio downloads from cloud servers (HTTP 403). We try
# several yt-dlp "player clients" in turn; if all fail, callers can fall back
# to YouTube's own captions via fetch_youtube_captions().
PLAYER_CLIENTS = [None, ["tv"], ["android_vr"], ["web_safari"], ["mweb"]]


def _base_opts() -> dict:
    return {
        "quiet": True,
        "no_warnings": True,
        # YouTube needs a JS runtime to solve its challenges (node via packages.txt on Streamlit Cloud)
        "js_runtimes": {"deno": {}, "node": {}},
    }


def download_youtube_audio(url: str) -> str:
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")
    last_error = None

    for clients in PLAYER_CLIENTS:
        ydl_opts = {
            **_base_opts(),
            "format": "bestaudio/best",
            "outtmpl": output_path,
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "wav",
                    "preferredquality": "192",
                }
            ],
        }
        if clients:
            ydl_opts["extractor_args"] = {"youtube": {"player_client": clients}}

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                filename = os.path.splitext(ydl.prepare_filename(info))[0] + ".wav"
            print(f"Downloaded audio (player client: {clients[0] if clients else 'default'})")
            return filename
        except yt_dlp.utils.DownloadError as e:
            last_error = e
            print(f"Audio download failed (player client: {clients[0] if clients else 'default'}): {e}")

    raise last_error


class NoCaptionsError(RuntimeError):
    pass


# Caption tracks to prefer, in order: English first, then Hindi
CAPTION_LANGS = ["en", "en-orig", "en-US", "en-GB", "en-IN", "hi", "hi-orig"]


def _pick_caption_track(info: dict):
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    for tracks in (manual, auto):
        for lang in CAPTION_LANGS:
            if lang in tracks:
                return lang, tracks[lang]
    for tracks in (manual, auto):
        for lang, fmts in tracks.items():
            if lang.startswith("en") and "-" not in lang:
                return lang, fmts
    return None, None


def _json3_to_text(data: dict) -> str:
    words = []
    for event in data.get("events", []):
        for seg in event.get("segs") or []:
            text = seg.get("utf8", "").replace("\n", " ").strip()
            if text:
                words.append(text)
    return re.sub(r"\s+", " ", " ".join(words)).strip()


def fetch_youtube_captions(url: str) -> str:
    """Return the video's caption text (manual or auto-generated) or raise."""
    last_error = None
    for clients in PLAYER_CLIENTS:
        opts = {**_base_opts(), "skip_download": True, "ignore_no_formats_error": True}
        if clients:
            opts["extractor_args"] = {"youtube": {"player_client": clients}}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                # process=False skips video-format selection, which can fail
                # ("Requested format is not available") even though captions exist
                info = ydl.extract_info(url, download=False, process=False)
                lang, fmts = _pick_caption_track(info)
                if not fmts:
                    raise NoCaptionsError("This video has no captions on YouTube.")
                fmt = next((f for f in fmts if f.get("ext") == "json3"), None)
                if fmt is None:
                    raise RuntimeError("No json3 caption format available.")
                data = json.loads(ydl.urlopen(fmt["url"]).read().decode("utf-8"))
            text = _json3_to_text(data)
            if not text:
                raise RuntimeError("Captions were empty.")
            print(f"Using YouTube captions ({lang}), {len(text.split())} words")
            return text
        except NoCaptionsError:
            raise
        except Exception as e:
            last_error = e
            print(f"Caption fetch failed (player client: {clients[0] if clients else 'default'}): {e}")
    raise last_error


def convert_to_wav(input_path: str) -> str:
    """Convert any audio/video file to WAV format using pydub."""
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000) #16khz
    audio.export(output_path, format="wav")
    return output_path



def chunk_audio(wav_path : str , chunk_minutes : int = 10) -> list:
    # 16 kHz mono keeps a 10-min chunk ~19 MB (under the 25 MB Groq API limit)
    audio = AudioSegment.from_wav(wav_path).set_channels(1).set_frame_rate(16000)
    chunk_ms = chunk_minutes * 60 * 1000 

    chunks = []

    for i, start in enumerate(range(0,len(audio),chunk_ms)):
        chunk = audio[start : start + chunk_ms]
        chunk_path = f"{wav_path}_chunk_{i}.wav"
        chunk.export(chunk_path , format = "wav")

        chunks.append(chunk_path)
    
    return chunks

def process_input(source: str) -> list:
    # Windows "Copy as path" wraps paths in quotes — strip them
    source = source.strip().strip('"').strip("'").strip()
    if source.startswith("http://") or source.startswith("https://"):
        print("Detected YouTube URL. Downloading audio...")
        wav_path = download_youtube_audio(source)
    else:
        print("Detected local file. Converting to WAV...")
        wav_path = convert_to_wav(source)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready — {len(chunks)} chunk(s) created.")
    return chunks


def is_url(source: str) -> bool:
    return source.startswith("http://") or source.startswith("https://")


def prepare_source(source: str):
    """
    Returns ("chunks", [wav paths]) normally, or ("transcript", text) when a
    YouTube audio download is blocked and the video's captions are used instead.
    """
    source = source.strip().strip('"').strip("'").strip()
    try:
        return "chunks", process_input(source)
    except yt_dlp.utils.DownloadError as audio_error:
        if not is_url(source):
            raise
        print("Audio download blocked — falling back to YouTube captions...")
        try:
            return "transcript", fetch_youtube_captions(source)
        except Exception as caption_error:
            raise RuntimeError(
                "YouTube blocked the audio download from this server, and the captions "
                f"fallback did not work ({caption_error}). "
                "Please download the video and upload the file using the uploader in the sidebar."
            ) from audio_error
