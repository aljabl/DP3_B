"""Catalog of saved songs and the snippets that belong to them."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
import filecmp
from hashlib import sha256
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
import unicodedata
from urllib.parse import quote
from uuid import uuid4

from dp3.config import STEM_NAMES
from dp3.audio.upload import bytes_match_file, normalize_artist


INVALID_TITLE_CHARS = frozenset('<>:"/\\|?*')


@dataclass(frozen=True)
class Stems:
    files: tuple[Path, ...]


@dataclass(frozen=True)
class Snippet:
    id: str
    length: int
    audio_file: Path
    stems: Stems
    features: Path


@dataclass(frozen=True)
class Song:
    id: str
    title: str
    artist: str | None
    snippets: tuple[Snippet, ...]


class SnippetAlreadySaved(FileExistsError):
    def __init__(self, snippet: Snippet, artist_updated: bool, artist_correction: tuple[str, str] | None = None):
        super().__init__(str(snippet.audio_file))
        self.snippet = snippet
        self.artist_updated = artist_updated
        self.artist_correction = artist_correction


def catalog_path(data_root: Path) -> Path:
    return data_root / "index" / "song_library.sqlite3"


def filename_for_title(title: str) -> str:
    name = "".join(char for char in title if char not in INVALID_TITLE_CHARS and ord(char) >= 32)
    name = name.strip(" .").encode()[:160].decode(errors="ignore").rstrip(" .")
    return name or "Uploaded song"


def _match_key(value: str | None) -> str:
    return " ".join(unicodedata.normalize("NFKC", value or "").casefold().split())


def _read_songs(connection: sqlite3.Connection, data_root: Path,
                title: str | None = None) -> list[Song]:
    query = """
        SELECT songs.id, songs.title, songs.artist, snippets.id, snippets.length, snippets.audio
        FROM songs LEFT JOIN snippets ON snippets.song_id = songs.id
    """
    matches = connection.execute(query + " ORDER BY songs.id, snippets.id") if title is None else (
        connection.execute(query + " WHERE songs.title_key = ? ORDER BY songs.id, snippets.id",
                           (_match_key(title),))
    )
    songs = {}
    for song_id, song_title, artist, snippet_id, length, audio in matches:
        if song_id not in songs:
            songs[song_id] = (song_title, artist, [])
        if snippet_id is not None:
            feature_dir = data_root / "features" / "user_added" / snippet_id
            stem_dir = data_root / "stems" / "user_added" / snippet_id
            songs[song_id][2].append(Snippet(
                snippet_id, length, data_root / "audio" / "user_added" / audio,
                Stems(tuple(path for path in sorted(stem_dir.glob("*.flac"))
                            if path.stem in STEM_NAMES)), feature_dir / "vectors.npz",
            ))
    return [Song(song_id, song_title, artist, tuple(snippets))
            for song_id, (song_title, artist, snippets) in songs.items()]


def catalog_snippets(data_root: Path) -> dict[str, tuple[Song, Snippet]]:
    path = catalog_path(data_root)
    if not path.is_file():
        return {}
    with closing(sqlite3.connect(path)) as connection:
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE name='snippets'").fetchone():
            return {}
        return {snippet.id: (song, snippet) for song in _read_songs(connection, data_root)
                for snippet in song.snippets}


def retired_snippet_ids(data_root: Path) -> set[str]:
    path = catalog_path(data_root)
    if not path.is_file():
        return set()
    with closing(sqlite3.connect(path)) as connection:
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE name='retired_snippets'").fetchone():
            return set()
        return {snippet_id for snippet_id, in connection.execute("SELECT id FROM retired_snippets")}


@contextmanager
def library_writer(data_root: Path):
    """Serialize matching and publishing so concurrent saves cannot claim the same length."""
    path = catalog_path(data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=30)) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.executescript("""
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS songs (
                id TEXT PRIMARY KEY, title TEXT NOT NULL, title_key TEXT NOT NULL, artist TEXT
            );
            CREATE INDEX IF NOT EXISTS songs_by_title ON songs(title_key);
            CREATE TABLE IF NOT EXISTS snippets (
                id TEXT PRIMARY KEY, song_id TEXT NOT NULL REFERENCES songs(id),
                length INTEGER NOT NULL, audio TEXT NOT NULL UNIQUE, legacy_audio TEXT
            );
            CREATE INDEX IF NOT EXISTS snippets_by_song ON snippets(song_id);
            CREATE TABLE IF NOT EXISTS retired_snippets (
                id TEXT PRIMARY KEY, legacy_audio TEXT NOT NULL, kept_id TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sidebar_clips (
                id TEXT PRIMARY KEY, title TEXT, artist TEXT, length INTEGER NOT NULL,
                source_start REAL NOT NULL, audio BLOB NOT NULL
            );
            COMMIT;
        """)
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            yield connection


def find_song(connection: sqlite3.Connection, data_root: Path,
              title: str, artist: str | None) -> Song | None:
    songs = _read_songs(connection, data_root, title)
    exact = [song for song in songs if _match_key(song.artist) == _match_key(artist)]
    if len(exact) == 1:
        return exact[0]
    if artist:
        uncredited = [song for song in songs if not song.artist]
        return uncredited[0] if len(uncredited) == 1 else None
    return songs[0] if len(songs) == 1 else None


def find_duplicate_audio(connection: sqlite3.Connection, data_root: Path, title: str,
                         length: int, audio: bytes, clip: bytes) -> tuple[Song, Snippet] | None:
    for song in _read_songs(connection, data_root, title):
        for snippet in song.snippets:
            if snippet.length == length and (
                bytes_match_file(snippet.audio_file, audio)
                or (clip != audio and bytes_match_file(snippet.audio_file, clip))
            ):
                return song, snippet
    return None


def claim_song(connection: sqlite3.Connection, song: Song | None,
               title: str, artist: str | None, *, data_root: Path, move) -> Song:
    artist = normalize_artist(artist)
    if song is None:
        song = Song(uuid4().hex, title, artist, ())
        connection.execute("INSERT INTO songs VALUES (?, ?, ?, ?)",
                           (song.id, song.title, _match_key(song.title), song.artist))
    elif not song.artist and artist:
        song = _set_song_artist(connection, data_root, song, artist, move)
    return song


def _set_song_artist(connection, data_root: Path, song: Song, artist: str, move) -> Song:
    connection.execute("UPDATE songs SET artist=? WHERE id=?", (artist, song.id))
    updated = Song(song.id, song.title, artist, song.snippets)
    for snippet in song.snippets:
        if snippet.audio_file.is_file():
            relocate_snippet(connection, data_root, updated, snippet, move)
    return next(candidate for candidate in _read_songs(connection, data_root, song.title)
                if candidate.id == song.id)


def correct_song_artist(data_root: Path, snippet_id: str, old_artist: str, artist: str) -> None:
    """Move saved audio after the user explicitly confirms an artist correction."""
    artist = normalize_artist(artist)
    if not artist or _match_key(old_artist) == _match_key(artist):
        raise ValueError("Enter a different artist name.")
    with audio_moves(data_root) as move, library_writer(data_root) as connection:
        songs = _read_songs(connection, data_root)
        song = next((item for item in songs if any(s.id == snippet_id for s in item.snippets)), None)
        if song is None or song.artist != old_artist:
            raise ValueError("The saved credit has changed. Look up the snippet again.")
        if any(not s.audio_file.is_file() for s in song.snippets):
            raise ValueError("A saved snippet is missing its audio file.")
        targets = [item for item in songs if _match_key(item.title) == _match_key(song.title)
                   and _match_key(item.artist) == _match_key(artist)]
        if not targets:
            _set_song_artist(connection, data_root, song, artist, move)
            return
        if len(targets) != 1:
            raise ValueError("Multiple songs already have that title and artist.")
        target = targets[0]
        for snippet in song.snippets:
            same_length = [item for item in target.snippets if item.length == snippet.length]
            if same_length:
                match = next((item for item in same_length
                              if _same_audio(snippet.audio_file, item.audio_file)), None)
                if match is None:
                    raise ValueError(f"The corrected artist already has different {snippet.length}s audio for this song.")
                _retire_snippet(connection, data_root, snippet, match.id, match.audio_file, move)
            else:
                connection.execute("UPDATE snippets SET song_id=? WHERE id=?", (target.id, snippet.id))
                relocate_snippet(connection, data_root, target, snippet, move)
        connection.execute("DELETE FROM songs WHERE id=?", (song.id,))


def _directory_name(value: str) -> str:
    name = "".join(quote(char, safe="") if char in INVALID_TITLE_CHARS or char == "%" or ord(char) < 32
                   else char for char in value).rstrip(" .")
    data = name.encode()
    if len(data) > 160 or not name or name in {".", ".."}:
        name = data[:140].decode(errors="ignore") + "-" + sha256(value.encode()).hexdigest()[:12]
    return name


def audio_destination(data_root: Path, song: Song, length: int, suffix: str) -> Path:
    title = _directory_name(song.title)
    artist = _directory_name(song.artist) if song.artist else "Unknown Artist"
    if song.artist and artist.casefold() == "unknown artist":
        artist = artist.replace(" ", "%20", 1)
    filename = f"{filename_for_title(song.title)}{suffix}"
    return data_root / "audio" / "user_added" / title / artist / f"{length}s" / filename


def ensure_length_dirs(artist_dir: Path) -> None:
    for length in (15, 30):
        (artist_dir / f"{length}s").mkdir(parents=True, exist_ok=True)


def _same_audio(source: Path, destination: Path) -> bool:
    return destination.is_file() and filecmp.cmp(source, destination, shallow=False)


def remove_old_audio(source: Path, destination: Path, audio_root: Path) -> None:
    try:
        if source == destination or not source.is_file() or not _same_audio(source, destination):
            return
        source.unlink(missing_ok=True)
    except OSError:
        return
    if source.parent.name in {"15s", "30s"}:
        for length in (15, 30):
            directory = source.parent.parent / f"{length}s"
            try:
                directory.rmdir()
            except OSError:
                continue
    for parent in source.parents:
        if parent == audio_root:
            break
        try:
            parent.rmdir()
        except FileNotFoundError:
            continue
        except OSError:
            break


@contextmanager
def audio_moves(data_root: Path):
    """Publish new paths before committing the catalog and retire old links afterward."""
    moves = []
    created = []

    def move(source: Path, destination: Path) -> None:
        if source == destination:
            return
        if destination.exists():
            if not _same_audio(source, destination):
                raise FileExistsError(destination)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                destination.hardlink_to(source)
            except OSError:
                with TemporaryDirectory(dir=destination.parent) as temp:
                    staged = Path(temp) / destination.name
                    shutil.copy2(source, staged)
                    staged.replace(destination)
            created.append(destination)
        moves.append((source, destination))

    try:
        yield move
    except Exception:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise
    else:
        audio_root = data_root / "audio" / "user_added"
        for source, destination in moves:
            remove_old_audio(source, destination, audio_root)


def relocate_snippet(connection: sqlite3.Connection, data_root: Path, song: Song,
                     snippet: Snippet, move) -> None:
    audio_root = data_root / "audio" / "user_added"
    source = snippet.audio_file
    destination = audio_destination(data_root, song, snippet.length, source.suffix)
    if source.parent == destination.parent:
        ensure_length_dirs(destination.parent.parent)
        return
    canonical = destination
    version = 2
    while True:
        relative = destination.relative_to(audio_root).as_posix()
        owner = connection.execute("SELECT id, song_id FROM snippets WHERE audio=?", (relative,)).fetchone()
        if owner is not None and owner[1] == song.id and _same_audio(source, destination):
            _retire_snippet(connection, data_root, snippet, owner[0], destination, move)
            return
        if owner is None and (not destination.exists() or _same_audio(source, destination)):
            break
        destination = canonical.with_stem(f"{canonical.stem} ({version})")
        version += 1
    move(source, destination)
    ensure_length_dirs(destination.parent.parent)
    connection.execute("UPDATE snippets SET audio=?, legacy_audio=? WHERE id=?", (
        relative, source.relative_to(audio_root).as_posix(), snippet.id,
    ))


def _retire_snippet(connection, data_root: Path, snippet: Snippet, kept_id: str,
                    destination: Path, move) -> None:
    move(snippet.audio_file, destination)
    audio_root = data_root / "audio" / "user_added"
    connection.execute("INSERT INTO retired_snippets VALUES (?, ?, ?)", (
        snippet.id, snippet.audio_file.relative_to(audio_root).as_posix(), kept_id,
    ))
    connection.execute("DELETE FROM snippets WHERE id=?", (snippet.id,))


def record_snippet(connection: sqlite3.Connection, data_root: Path, song: Song,
                   snippet_id: str, length: int, audio: Path) -> None:
    audio_root = data_root / "audio" / "user_added"
    connection.execute("INSERT INTO snippets VALUES (?, ?, ?, ?, NULL)", (
        snippet_id, song.id, length, audio.relative_to(audio_root).as_posix(),
    ))
