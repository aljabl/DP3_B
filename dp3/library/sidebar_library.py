"""Store playable sidebar clips and restore them with indexed library audio."""

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3

from .catalog import catalog_path, catalog_snippets, library_writer
from dp3.config import SEARCH_CLIP_SECONDS
from dp3.audio.upload import AudioUploadError, UploadedAudio, inspect_audio, prepare_search_clip, whole_clip_audio


def save_sidebar_clip(data_root: Path, audio_id: str, upload: UploadedAudio) -> None:
    if upload.clip_bytes is None:
        return
    start = (upload.original_clip_start or 0.0) + (upload.clip_start_seconds or 0.0)
    with library_writer(data_root) as connection:
        connection.execute("""
            INSERT INTO sidebar_clips VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET title=excluded.title, artist=excluded.artist,
                length=excluded.length, source_start=excluded.source_start, audio=excluded.audio
        """, (audio_id, upload.title, upload.artist, upload.clip_seconds, start, upload.clip_bytes))


def _load_clip(name: str, audio: bytes, title: str | None, artist: str | None,
               length: int, source_start: float = 0.0, *, wav: bool = False) -> UploadedAudio:
    upload = inspect_audio(name, audio)
    upload.clip_bytes = audio if wav else whole_clip_audio(upload, None)
    upload.clip_start_seconds = 0.0
    upload.original_clip_start = source_start
    upload.clip_seconds = length
    upload.title = title
    upload.artist = artist
    return upload


def load_sidebar_library(data_root: Path) -> dict[str, UploadedAudio]:
    path = catalog_path(data_root)
    if not path.is_file():
        return {}
    uploads = {}
    matching = {}
    with closing(sqlite3.connect(path)) as connection:
        if connection.execute("SELECT 1 FROM sqlite_master WHERE name='sidebar_clips'").fetchone():
            for audio_id, title, artist, length, start, audio in connection.execute(
                "SELECT id, title, artist, length, source_start, audio FROM sidebar_clips ORDER BY rowid"
            ):
                try:
                    uploads[audio_id] = _load_clip(f"{audio_id}.wav", audio, title, artist, length, start, wav=True)
                    matching[(length, sha256(audio).digest())] = audio_id
                except AudioUploadError:
                    continue
    for song, snippet in catalog_snippets(data_root).values():
        try:
            upload = _load_clip(snippet.audio_file.name, snippet.audio_file.read_bytes(),
                                song.title, song.artist, snippet.length)
        except (OSError, AudioUploadError):
            continue
        audio_id = matching.get((snippet.length, sha256(upload.clip_bytes).digest()))
        if audio_id is not None:
            upload = uploads[audio_id]
            upload.title = song.title
            upload.artist = song.artist
        else:
            uploads[f"saved_{snippet.id}"] = upload
        upload.saved_snippet_id = snippet.id
    clips = {}
    for audio_id, upload in uploads.items():
        if upload.clip_seconds != SEARCH_CLIP_SECONDS:
            audio_id = f"window15_{audio_id}"
            if audio_id in uploads:
                continue
        try:
            prepare_search_clip(upload, stored=True)
        except AudioUploadError:
            continue
        clips[audio_id] = upload
    return clips
