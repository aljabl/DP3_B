"""Audio sources shared by offline separation and search."""

from hashlib import sha256
from pathlib import Path

from dp3.audio.upload import AUDIO_SUFFIXES


def full_song_paths(data_root: Path) -> dict[str, Path]:
    folder = data_root / "audio" / "other" / "full_songs"
    return {
        sha256(path.relative_to(folder).as_posix().encode()).hexdigest(): path
        for path in sorted(folder.rglob("*"))
        if path.is_file() and path.suffix.casefold() in AUDIO_SUFFIXES | {".flac", ".aiff", ".ogg"}
    }
