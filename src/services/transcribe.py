import importlib.util
import os
import logging

logger = logging.getLogger("starfarm.transcribe")

MLX_MODEL_MAPPING = {
    "tiny": "mlx-community/whisper-tiny",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo"
}


# Starfarm 1.9.1: one video per link, and a length / size cap. Without them a link with
# "&list=..." made yt-dlp download the WHOLE playlist before failing.
MAX_VIDEO_SECONDS = int(os.getenv("STARFARM_YT_MAX_MINUTES", "120")) * 60
MAX_AUDIO_BYTES = 500 * 1024 * 1024
MODEL_SIZES = tuple(MLX_MODEL_MAPPING)          # accepted Whisper sizes (form input is validated)


def _duration_filter(info, *, incomplete=False):
    dur = info.get("duration")
    if dur and dur > MAX_VIDEO_SECONDS:
        return f"video is {int(dur) // 60} min long; the limit is {MAX_VIDEO_SECONDS // 60} min"
    return None


def youtube_metadata(info: dict) -> dict:
    """Publication date and channel of a video (yt-dlp info dict).

    AgriSignal's emergence ranking needs the PUBLICATION date and the independent
    PUBLISHER. Before 1.9.1 every YouTube document was saved with no date and the
    same source "YouTube", so all videos counted as one publisher.
    """
    import datetime
    published = None
    raw = info.get("upload_date") or info.get("release_date")
    if raw and len(str(raw)) == 8 and str(raw).isdigit():
        try:
            published = datetime.datetime.strptime(str(raw), "%Y%m%d").replace(tzinfo=datetime.timezone.utc)
        except ValueError:
            published = None
    channel = info.get("channel") or info.get("uploader") or ""
    return {"published_at": published, "channel": channel,
            "channel_id": info.get("channel_id") or info.get("uploader_id") or "",
            "duration": info.get("duration"), "language": info.get("language") or ""}


INSTALL_HINT = "Transcription needs the optional extra: `uv sync --inexact --extra transcribe` (and ffmpeg)."


def is_available() -> bool:
    return (importlib.util.find_spec("yt_dlp") is not None and
            (importlib.util.find_spec("faster_whisper") is not None
             or importlib.util.find_spec("mlx_whisper") is not None))


def get_available_devices() -> list[str]:
    """
    Returns the list of available execution devices on the current host.
    Ordered by priority (best accelerator first).
    """
    devices = []
    try:
        import torch
    except ImportError:          # torch is optional; faster-whisper runs on CPU via CTranslate2
        return ["cpu"]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    devices.append("cpu")
    return devices


def download_audio_from_youtube(url: str, output_dir: str, meta: dict | None = None) -> tuple[str, str]:
    """
    Download audio from a YouTube URL and convert it to .m4a format.
    Returns: (audio_file_path, video_title). When ``meta`` is a dict it is filled
    with ``youtube_metadata()`` (publication date, channel).
    """
    if not is_available():
        raise RuntimeError(INSTALL_HINT)
    import yt_dlp
    os.makedirs(output_dir, exist_ok=True)
    
    # We want a unique template to prevent collisions
    out_template = os.path.join(output_dir, "%(id)s.%(ext)s")
    
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': out_template,
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'm4a',
            'preferredquality': '192',
        }],
        'quiet': True,
        'no_warnings': True,
        'noplaylist': True,
        'match_filter': _duration_filter,
        'max_filesize': MAX_AUDIO_BYTES,
        'extractor_args': {
            'youtube': {
                'player_client': ['android', 'ios']
            }
        }
    }
    
    logger.info(f"Downloading audio from YouTube URL: {url}")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info.get("_type") == "playlist" or "entries" in info:
            raise ValueError("This link is a playlist or channel; paste the link of one video.")
        video_id = info["id"]
        video_title = info.get("title", "YouTube Video")
        if meta is not None:
            meta.update(youtube_metadata(info))
        
        # After conversion, the file will be .m4a
        audio_path = os.path.join(output_dir, f"{video_id}.m4a")
        if not os.path.exists(audio_path):
            reason = _duration_filter(info)
            if reason:
                raise ValueError(f"Not downloaded: {reason} (STARFARM_YT_MAX_MINUTES).")
            raise FileNotFoundError(f"Expected audio file not found at {audio_path}")
            
        logger.info(f"Audio downloaded successfully: {audio_path} (Title: {video_title})")
        return audio_path, video_title


_whisper_cache: dict = {}


def transcribe_audio(audio_path: str, model_size: str, device: str) -> dict:
    """
    Transcribe the audio file using either mlx_whisper (for Apple Silicon MPS) or standard openai-whisper.
    Returns the transcription result dictionary (containing 'text' and optionally segments).
    """
    if model_size not in MODEL_SIZES:       # never pass a free-form repo id / path to the model loader
        raise ValueError(f"Unknown Whisper model size {model_size!r}. Choose one of: {', '.join(MODEL_SIZES)}.")
    logger.info(f"Starting transcription on device '{device}' using model size '{model_size}' for: {audio_path}")
    
    if device == "mps":
        try:
            import mlx_whisper
            repo_name = MLX_MODEL_MAPPING.get(model_size, f"mlx-community/whisper-{model_size}")
            logger.info(f"Using Apple MLX-Whisper with model repository: {repo_name}")
            result = mlx_whisper.transcribe(
                audio_path,
                path_or_hf_repo=repo_name,
                verbose=False
            )
            return result
        except ImportError:
            logger.warning("mlx_whisper is not installed. Falling back to faster-whisper on CPU.")
            device = "cpu"
            
    # Fallback to faster-whisper (for CPU, CUDA, or if mlx-whisper is missing on MPS)
    from faster_whisper import WhisperModel
    
    # Select optimal compute type
    if device == "cuda":
        compute_type = "float16"
    else:
        compute_type = "int8"  # int8 is extremely fast on CPU
        
    logger.info(f"Using faster-whisper with device: {device} (compute_type: {compute_type})")
    key = (model_size, device, compute_type)
    model = _whisper_cache.get(key)
    if model is None:                       # loading a Whisper model takes seconds: keep it
        _whisper_cache.clear()
        model = _whisper_cache[key] = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, info = model.transcribe(audio_path, beam_size=5)
    
    # Reconstruct text by joining segments
    text = "".join([segment.text for segment in segments])
    return {"text": text}
