"""Move saved snippets into title, artist, and length folders."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from uuid import uuid4

from . import config
from .library import (_read_songs, audio_destination, audio_moves, claim_song, find_song,
                      library_writer, record_snippet, relocate_snippet, remove_old_audio)
from .upload import (ALAC_SUFFIXES, CLIP_SECONDS, CLIP_TOLERANCE_SECONDS, MIME_TYPES,
                     inspect_audio, normalize_artist, saved_audio_path, song_identity)


@dataclass(frozen=True)
class LegacyClip:
    id: str
    title: str
    artist: str | None
    length: int
    audio: Path


@dataclass(frozen=True)
class MigrationReport:
    imported: int
    without_audio: tuple[str, ...]
    invalid: tuple[str, ...]
    relocated: int = 0


def _legacy_clips(data_root: Path, registered: set[str], known_audio: set[Path],
                  without_audio: list[str], invalid: list[str]) -> list[LegacyClip]:
    audio_root = data_root / "audio" / "user_added"
    features_root = data_root / "features" / "user_added"
    clips = []
    for path in sorted(features_root.glob("*/meta.json")):
        snippet_id = path.parent.name
        if snippet_id in registered or snippet_id.startswith("."):
            continue
        try:
            meta = json.loads(path.read_text())
            audio = saved_audio_path(data_root, snippet_id, meta["song_filename"])
            known_audio.add(audio)
            if not audio.is_file():
                without_audio.append(meta.get("title") or audio.name)
                continue
            title, artist = song_identity(audio.name, meta.get("title"), meta.get("artist"))
            length = int(meta.get("clip_seconds", CLIP_SECONDS))
            clips.append(LegacyClip(snippet_id, title, normalize_artist(artist), length, audio))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            invalid.append(f"{path}: {exc}")

    # Some early uploads have audio files without a feature record.
    for audio in sorted(set(audio_root.glob("*")) | set(audio_root.glob("*/*"))):
        if (not audio.is_file() or audio in known_audio
                or audio.suffix.lower() not in MIME_TYPES.keys() | ALAC_SUFFIXES):
            continue
        try:
            upload = inspect_audio(audio.name, audio.read_bytes())
            length = 15 if abs(upload.duration_seconds - 15) <= CLIP_TOLERANCE_SECONDS else CLIP_SECONDS
            clips.append(LegacyClip(uuid4().hex, upload.title or audio.stem,
                                    upload.artist, length, audio))
        except (OSError, ValueError) as exc:
            invalid.append(f"{audio}: {exc}")
    return sorted(clips, key=lambda clip: clip.artist is None)


def migrate_library(data_root: Path) -> MigrationReport:
    """Import clips once, retaining their snippet IDs and existing search assets."""
    audio_root = data_root / "audio" / "user_added"
    without_audio = []
    invalid = []
    relocated = 0
    with audio_moves(data_root) as move, library_writer(data_root) as connection:
        existing = connection.execute("SELECT id, audio, legacy_audio FROM snippets").fetchall()
        retired = connection.execute("SELECT id, legacy_audio FROM retired_snippets").fetchall()
        registered = {snippet_id for snippet_id, *_ in [*existing, *retired]}
        known_audio = {audio_root / path for _, current, old in existing for path in (current, old) if path}
        known_audio.update(audio_root / path for _, path in retired)
        clips = _legacy_clips(data_root, registered, known_audio, without_audio, invalid)
        for song in _read_songs(connection, data_root):
            ordered = sorted(song.snippets, key=lambda snippet: (
                not (snippet.features.is_file() and snippet.stems.files), -len(snippet.stems.files),
            ))
            for snippet in ordered:
                if not snippet.audio_file.is_file():
                    without_audio.append(song.title)
                    continue
                destination = audio_destination(data_root, song, snippet.length, snippet.audio_file.suffix)
                relocated += snippet.audio_file.parent != destination.parent
                relocate_snippet(connection, data_root, song, snippet, move)
        for clip in clips:
            match = find_song(connection, data_root, clip.title, clip.artist)
            song = claim_song(connection, match, clip.title, clip.artist, data_root=data_root, move=move)
            record_snippet(connection, data_root, song, clip.id, clip.length, clip.audio)
            song = next(item for item in _read_songs(connection, data_root, song.title) if item.id == song.id)
            snippet = next(item for item in song.snippets if item.id == clip.id)
            relocate_snippet(connection, data_root, song, snippet, move)
        linked = connection.execute("""
            SELECT legacy_audio, audio FROM snippets WHERE legacy_audio IS NOT NULL
            UNION ALL
            SELECT retired.legacy_audio, snippets.audio FROM retired_snippets retired
            JOIN snippets ON snippets.id = retired.kept_id
        """).fetchall()
    for old, new in linked:
        remove_old_audio(audio_root / old, audio_root / new, audio_root)
    return MigrationReport(len(clips), tuple(without_audio), tuple(invalid), relocated)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=config.DATA)
    report = migrate_library(parser.parse_args().data_root)
    print(f"Imported {report.imported} saved snippets.")
    print(f"Relocated {report.relocated} catalogued snippets.")
    for title in report.without_audio:
        print(f"Missing audio: {title}")
    for item in report.invalid:
        print(f"Could not import: {item}")


if __name__ == "__main__":
    main()
