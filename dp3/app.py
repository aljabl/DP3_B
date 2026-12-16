"""Streamlit interface for uploading, separating, and searching music stems."""

from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache, partial
from hashlib import sha256
from html import escape
import logging
from pathlib import Path
import sqlite3

import numpy as np
import streamlit as st

from dp3 import config
from dp3.audio.upload import (
    AudioUploadError,
    UploadedAudio,
    inspect_audio,
    normalize_title_artist,
    prepare_search_clip,
)
from dp3.library.catalog import SnippetAlreadySaved, catalog_path, correct_song_artist
from dp3.library.save_audio import save_and_index_upload
from dp3.library.sidebar_library import load_sidebar_library, save_sidebar_clip
from dp3.library.stem_service import DATA_ROOT, load_cached_stems, load_or_separate, stem_cache_key
from dp3.library.window_index import (
    build_window_index,
    index_failure_count,
    index_progress,
    load_window_index,
    window_index_path,
)
from dp3.library.window_jobs import WindowBuild
from dp3.query import muq_search, stem_umap
from dp3.query.search import (
    SearchResult,
    SimilarityIndex,
    catalog_excerpt_seconds,
    catalog_window_start,
    excerpt_file_bytes,
    query_window_descriptors,
)
from dp3.ui.crop_window import format_crop_time
from dp3.ui.umap_player import show_umap_player
from dp3.ui.umap_view import CatalogMap, render_umap_neighborhood
from dp3.ui.widgets import EMPTY_MAP, apply_style, install_stem_pane_resizer, waveform_player_html


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchView:
    matches: list[SearchResult]
    neighborhood: CatalogMap | None = None


@st.cache_resource
def get_separator():
    """Load Demucs only when an uncached clip needs separation."""
    from dp3.audio.separation import StemSeparator

    return StemSeparator()


@st.cache_resource
def _load_similarity_index(index_version: tuple[int | str, ...], data_root: Path) -> SimilarityIndex:
    return SimilarityIndex.load(data_root)


def _file_version(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return 0


@lru_cache(maxsize=8)
def _catalog_index_revision(path: Path, version: int) -> str:
    if not version:
        return ""
    digest = sha256()
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        tables = {name for name, in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ("songs", "snippets", "retired_snippets"):
            if table in tables:
                rows = connection.execute(f"SELECT * FROM {table} ORDER BY id").fetchall()
                digest.update(repr(rows).encode())
    return digest.hexdigest()


def get_similarity_index() -> SimilarityIndex:
    """Reload when the table or saved uploads change."""
    folder = DATA_ROOT / "index"
    version = tuple(_file_version(folder / name)
                    for name in ("embeddings.npz", "embeddings_index.csv"))
    user_features = DATA_ROOT / "features" / "user_added"
    catalog = catalog_path(DATA_ROOT)
    library_version = (_file_version(user_features), _catalog_index_revision(catalog, _file_version(catalog)))
    full_song_version = (_file_version(DATA_ROOT / "audio" / "other" / "full_songs"),
                         _file_version(DATA_ROOT / "stems" / "other"))
    return _load_similarity_index((*version, *library_version, *full_song_version), DATA_ROOT)


@lru_cache(maxsize=6)
def _cached_window_index(stem: str, seconds: int, database_version: tuple[int, int],
                         base_index: SimilarityIndex) -> SimilarityIndex:
    return load_window_index(base_index, stem, seconds)


def get_window_index(stem: str, base_index: SimilarityIndex, seconds: int) -> SimilarityIndex:
    return _cached_window_index(stem, seconds, _window_version(base_index, seconds), base_index)


def _window_version(base_index: SimilarityIndex, seconds: int) -> tuple[int, int]:
    path = window_index_path(base_index.data_root, seconds)
    journal = path.with_name(path.name + "-wal")
    return _file_version(path), _file_version(journal)


@st.cache_data(max_entries=16, show_spinner=False)
def _cached_index_status(seconds: int, version: tuple[int, int], base_id: int,
                         _base: SimilarityIndex) -> tuple[int, int, int]:
    complete, total = index_progress(_base, seconds)
    failures = index_failure_count(_base, seconds) if complete == total else 0
    return complete, total, failures


def _index_status(index: SimilarityIndex, seconds: int) -> tuple[int, int, int]:
    return _cached_index_status(seconds, _window_version(index, seconds), id(index), index)


@st.cache_resource
def _window_build(data_root: Path) -> WindowBuild:
    return WindowBuild(15, partial(build_window_index, refresh_existing=False))


@st.cache_resource
def _muq_job(data_root: Path, seconds: int) -> WindowBuild:
    return WindowBuild(seconds, muq_search.build)


@st.fragment(run_every=3)
def _muq_progress(job: WindowBuild, path: Path) -> None:
    running, _ = job.status()
    if not running:
        st.rerun()
    st.caption(f"Preparing MuQ embeddings… {muq_search.count_stems(path):,} stems indexed. "
               "You can search the available stems while indexing continues.")


@st.fragment(run_every=2)
def _show_window_build_progress(index: SimilarityIndex, job: WindowBuild) -> None:
    running, _ = job.status()
    if not running:
        st.rerun()
    try:
        complete, total, _ = _index_status(index, 15)
    except sqlite3.OperationalError:
        st.caption("Preparing 15-second search windows…")
    else:
        st.progress(complete / max(total, 1), text=f"Indexing 15-second windows for {complete}/{total} songs")


def _prepare_short_search(audio_id: str) -> tuple[SimilarityIndex | None, bool]:
    try:
        index = get_similarity_index()
        complete, total, failed = _index_status(index, 15)
    except Exception as exc:
        st.error(f"Could not check the 15-second index: {exc}")
        return None, False
    if complete == total:
        if failed:
            st.warning(f"{failed} saved songs could not be decoded for 15-second search.")
        return index, True

    job = _window_build(index.data_root)
    job.request(index)
    running, error = job.status()
    if running:
        _show_window_build_progress(index, job)
    elif error:
        st.error(f"Could not build the 15-second index: {error}")
        if st.button("Retry 15-second indexing", key=f"retry_windows_{audio_id}"):
            job.request(index, retry=True)
            st.rerun()
    else:
        complete, total, _ = _index_status(index, 15)
        return index, complete == total
    return index, False


def add_uploads(uploads: dict[str, UploadedAudio], files: list) -> list[str]:
    """Copy newly uploaded files into the current session's memory."""
    added = []
    for file in files:
        data = file.getvalue()
        audio_id = sha256(data).hexdigest()
        if audio_id in uploads:
            continue
        try:
            upload = inspect_audio(file.name, data)
            prepare_search_clip(upload)
        except AudioUploadError as exc:
            st.error(f"{file.name}: {exc}")
            continue
        indexed = next((key for key, item in uploads.items()
                        if key.startswith(("saved_", "window15_saved_"))
                        and item.clip_bytes == upload.clip_bytes), None)
        if indexed is not None:
            saved = uploads.pop(indexed)
            upload.title, upload.artist = saved.title, saved.artist
            upload.saved_snippet_id = saved.saved_snippet_id
        uploads[audio_id] = upload
        _keep_library_clip(upload, audio_id)
        added.append(audio_id)
    return added


def _select_audio(audio_id: str) -> None:
    st.session_state["selected_audio_id"] = audio_id
    st.session_state["open_stem_pane"] = True
    st.session_state.pop("checked_stem_cache", None)


def _accept_uploads() -> None:
    files = st.session_state["upload_drop_zone"]
    previous = st.session_state.get("uploader_file_ids", set())
    st.session_state["uploader_file_ids"] = {file.file_id for file in files}
    added = add_uploads(st.session_state["audio_uploads"],
                        (file for file in files if file.file_id not in previous))
    if added:
        _select_audio(added[-1])


def _select_stem(clip_key: str, stem: str) -> None:
    st.session_state[f"selected_stem_{clip_key}"] = stem


def _keep_library_clip(upload: UploadedAudio, audio_id: str) -> None:
    try:
        save_sidebar_clip(DATA_ROOT, audio_id, upload)
    except (OSError, sqlite3.Error) as exc:
        st.warning(f"Could not keep this clip for the next restart: {exc}")


def _update_song_metadata(upload: UploadedAudio, audio_id: str) -> None:
    """Apply edits to the metadata used by both disk-save paths."""
    title_key = f"song_title_{audio_id}"
    artist_key = f"song_artist_{audio_id}"
    title, artist = normalize_title_artist(st.session_state[title_key], st.session_state[artist_key])
    upload.title = title or Path(upload.name).stem
    upload.artist = artist
    st.session_state[title_key] = upload.title
    st.session_state[artist_key] = artist or ""
    _keep_library_clip(upload, audio_id)
    st.session_state["refresh_library"] = True


def show_library(uploads: dict[str, UploadedAudio], selected_id: str | None) -> None:
    """Render the upload controls and the session's song list."""
    with st.container(key="library_panel"):
        st.html('<div class="eyebrow">LIBRARY</div>')

        with st.container(key="library_filter"):
            filter_text = st.text_input(
                "Filter songs",
                placeholder="Filter songs",
                label_visibility="collapsed",
                key="library_filter_text",
            ).casefold()

        library = [(audio_id, upload) for audio_id, upload in uploads.items()
                   if upload.clip_bytes is not None]
        visible = [
            (audio_id, upload)
            for audio_id, upload in library
            if filter_text in upload.display_title.casefold()
            or filter_text in upload.display_artist.casefold()
        ]
        with st.container(key="library_song_list"):
            if not library:
                st.caption("Your saved clips will appear here.")
            elif not visible:
                st.caption("No songs match this filter.")

            for audio_id, upload in visible:
                row_key = "selected_song_row" if audio_id == selected_id else f"song_row_{audio_id}"
                with st.container(key=row_key, gap="xxsmall"):
                    choose, duration = st.columns([3, 1], gap="small", vertical_alignment="center")
                    with choose:
                        st.button(
                            upload.display_title,
                            key=f"choose_audio_{audio_id}",
                            on_click=_select_audio,
                            args=(audio_id,),
                            use_container_width=True,
                            type="tertiary",
                        )
                        st.html(f'<h3 class="artist-heading library-artist">'
                                f'{escape(upload.display_artist)}</h3>')
                    with duration:
                        duration_seconds = min(upload.duration_seconds, upload.clip_seconds)
                        minutes, seconds = divmod(round(duration_seconds), 60)
                        st.caption(f"{minutes}:{seconds:02d}")
                    st.html(
                        waveform_player_html(
                            upload.clip_bytes,
                            key=f"library_{audio_id}",
                            label=f"{upload.display_title} by {upload.display_artist} in library",
                            bars=28,
                            compact=True,
                        ),
                        unsafe_allow_javascript=True,
                    )

        with st.container(key="library_drop"):
            st.file_uploader(
                "Upload a 15-second WAV, MP3, or ALAC snippet",
                type=["wav", "mp3", "m4a", "mp4", "caf"],
                accept_multiple_files=True,
                key="upload_drop_zone",
                on_change=_accept_uploads,
                label_visibility="collapsed",
                help="Trim your audio to 15 seconds before uploading.",
            )
            st.html('<div class="upload-hint">15-second snippets<br>WAV, MP3, or ALAC</div>')



def show_song_audio(upload: UploadedAudio, audio_id: str) -> bool:
    """Render playback for the prepared search excerpt."""
    title_key = f"song_title_{audio_id}"
    artist_key = f"song_artist_{audio_id}"
    st.session_state.setdefault(title_key, upload.display_title)
    st.session_state.setdefault(artist_key, upload.artist or "")
    st.html('<div class="eyebrow">SONG</div>')
    st.text_input("Song title", key=title_key, label_visibility="collapsed",
                  on_change=_update_song_metadata, args=(upload, audio_id))
    st.text_input("Artist", key=artist_key, label_visibility="collapsed",
                  placeholder="Unknown Artist", on_change=_update_song_metadata,
                  args=(upload, audio_id))

    if upload.clip_bytes is None or upload.clip_seconds != config.SEARCH_CLIP_SECONDS:
        st.info("Select a 15-second snippet to search.")
        return False
    with st.container(key="mix_player"):
        st.html(
            waveform_player_html(
                upload.clip_bytes,
                key=f"mix_{audio_id}",
                label=f"{upload.display_title} by {upload.display_artist}",
                bars=42,
            ),
            unsafe_allow_javascript=True,
        )
    return True


def show_stems(stems: dict[str, bytes], clip_key: str) -> str | None:
    """Show the selected model's stems with on-demand playback."""
    selected = st.session_state.get(f"selected_stem_{clip_key}")
    st.html('<div class="eyebrow stems-heading">STEMS</div>')

    for stem in config.STEM_NAMES:
        if stem not in stems:
            continue
        row_key = "selected_stem_row" if stem == selected else f"stem_row_{stem}"
        with st.container(key=row_key, gap="xxsmall"):
            label, player = st.columns(
                [1.0, 2.6], gap="xxsmall", vertical_alignment="center"
            )
            with label:
                st.button(
                    stem.capitalize(),
                    key=f"select_stem_{clip_key}_{stem}",
                    on_click=_select_stem,
                    args=(clip_key, stem),
                    type="tertiary",
                    use_container_width=True,
                )
            with player:
                st.html(
                    waveform_player_html(
                        stems[stem],
                        key=f"stem_{clip_key}_{stem}",
                        label=f"{stem.capitalize()} stem",
                        bars=22,
                        compact=True,
                    ),
                    unsafe_allow_javascript=True,
                )
    return selected


def show_separation(upload: UploadedAudio, audio_id: str, clip_key: str) -> dict[str, bytes] | None:
    stem_results: dict[str, dict[str, bytes]] = st.session_state.setdefault("stem_results", {})
    stems = stem_results.get(clip_key)
    checked = st.session_state.setdefault("checked_stem_cache", set())
    if upload.original_clip_start is not None and stems is None and clip_key not in checked:
        stems = load_cached_stems(upload, stem_results, data_root=DATA_ROOT)
        checked.add(clip_key)
    saved_clips = st.session_state.setdefault("saved_search_clips", set())
    save_key = (clip_key, upload.clip_seconds, upload.title, upload.artist)
    corrections = st.session_state.setdefault("artist_corrections", {})
    with st.container(key="separation_actions"):
        separate, save = st.columns([1, 1.2], gap="small", vertical_alignment="center")
        with save:
            save_to_disk = st.checkbox(
                "Save snippet and stems to disk",
                key=f"save_snippet_to_disk_{audio_id}",
                persist_state="session",
                help="Click Separate to save the clip and stems and add them to similarity search.",
            )
        should_save = save_to_disk and save_key not in saved_clips
        with separate:
            clicked = st.button(
                "Separate into 4 stems",
                key=f"separate_{audio_id}", use_container_width=True,
                disabled=stems is not None and not should_save,
            )
    if clicked:
        with st.spinner("Separating and saving stems..." if should_save
                        else "Checking cached stems and running Demucs if needed..."):
            try:
                if should_save:
                    save_and_index_upload(upload, upload.display_title, stem_results, get_separator)
                    saved_clips.add(save_key)
                    st.session_state[f"disk_save_notice_{clip_key}"] = (
                        "Saved the snippet and stems to disk for similarity search."
                    )
                else:
                    load_or_separate(upload, stem_results, get_separator)
            except SnippetAlreadySaved as exc:
                saved_clips.add(save_key)
                notice = f"A {exc.snippet.length}-second snippet is already saved."
                if exc.artist_updated:
                    notice += " Updated the artist on the existing song."
                if exc.artist_correction:
                    corrections[save_key] = (exc.snippet.id, *exc.artist_correction)
                st.session_state[f"disk_save_notice_{clip_key}"] = notice
                st.rerun()
            except Exception as exc:
                st.error(f"Could not separate or save this clip: {exc}")
            else:
                st.rerun()
    if notice := st.session_state.pop(f"disk_save_notice_{clip_key}", None):
        st.success(notice)
    if correction := corrections.get(save_key):
        snippet_id, old_artist, artist = correction
        st.caption(f"Currently saved under {old_artist}. This correction applies to all saved lengths of this song.")
        if st.button(f"Correct saved artist to {artist}", key=f"correct_artist_{audio_id}"):
            try:
                correct_song_artist(DATA_ROOT, snippet_id, old_artist, artist)
            except (OSError, ValueError) as exc:
                st.error(f"Could not correct the saved artist: {exc}")
            else:
                del corrections[save_key]
                st.session_state.pop("search_results", None)
                st.session_state[f"disk_save_notice_{clip_key}"] = f"Saved artist updated to {artist}."
                st.rerun()
    return stems


def _features_search_view(stem: str, index: SimilarityIndex, query: dict[str, np.ndarray],
                          results: list[SearchResult]) -> SearchView:
    if stem not in stem_umap.STEMS or not results:
        return SearchView(results)
    try:
        featured = results[:3]
        neighborhood = stem_umap.project_neighborhood(stem, index, query, featured)
        return SearchView(results, render_umap_neighborhood(stem, neighborhood, featured,
                                                           index.song_metadata))
    except FileNotFoundError:
        return SearchView(results)
    except Exception:
        logger.exception("Could not render the %s UMAP neighborhood", stem)
        return SearchView(results)


def show_song_panel(upload: UploadedAudio, audio_id: str) -> tuple[
    str | None, SearchView | None, tuple[float, float] | None,
]:
    """Prepare the query clip, dispatch the selected search, and return its view."""
    with st.container(key="song_panel", gap="xxsmall"):
        if not show_song_audio(upload, audio_id):
            return None, None, None

        # Get playable stems before asking the user which one to search.
        clip_key = stem_cache_key(upload)
        stems = show_separation(upload, audio_id, clip_key)
        if stems is None:
            return None, None, None

        st.html('<div class="separated-status">Separated ✓</div>')
        search_seconds = config.SEARCH_CLIP_SECONDS
        selected_stem = show_stems(stems, clip_key)
        if selected_stem is None:
            _prepare_short_search(audio_id)
            return None, None, None
        searches: dict[tuple, SearchView] = st.session_state.setdefault(
            "search_results", {}
        )
        with st.container(key="search_action", gap="small"):
            st.html(
                '<div class="selected-label">Selected stem</div>'
                f'<div class="selected-name">{selected_stem.capitalize()}</div>'
            )
            method = st.radio("Search using", ("Features", "MuQ model"), horizontal=True,
                              key="search_method")
            use_muq = method == "MuQ model"
            base_index, ready = None, True
            # Each search method prepares its own window index.
            if use_muq:
                try:
                    base_index = get_similarity_index()
                    job = _muq_job(base_index.data_root, search_seconds)
                    job.request(base_index)
                    running, error = job.status()
                    if running:
                        _muq_progress(job, muq_search.index_path(base_index.data_root, search_seconds))
                    elif error:
                        st.error(f"MuQ indexing stopped: {error}")
                        if st.button("Retry MuQ indexing"):
                            job.request(base_index, retry=True)
                            st.rerun()
                except Exception as exc:
                    st.error(f"Could not prepare MuQ search: {exc}")
                    ready = False
            else:
                base_index, ready = _prepare_short_search(audio_id)

            # Keep results tied to the clip, stem, method, and current catalog.
            search_key = (clip_key, selected_stem, search_seconds, method, id(base_index), "catalog-playback")
            if st.button("⌕  Find similar", key=f"search_button_{clip_key}",
                         use_container_width=True, disabled=not ready):
                with st.spinner(f"Searching with {method}…"):
                    try:
                        if use_muq:
                            found = muq_search.search(
                                base_index, stems[selected_stem], selected_stem, search_seconds, upload, limit=3,
                            )
                            searches[search_key] = SearchView(found)
                        else:
                            query = query_window_descriptors(
                                upload.clip_bytes, stems[selected_stem], selected_stem,
                                0.0, search_seconds,
                            )
                            index = get_window_index(selected_stem, base_index, search_seconds)
                            found = index.search(
                                selected_stem, query, upload=upload, limit=3,
                                distinct_songs=True,
                                query_stem_bytes=stems[selected_stem],
                            )
                            searches[search_key] = _features_search_view(
                                selected_stem, index, query, found,
                            )
                    except Exception as exc:
                        st.error(f"Could not search this stem: {exc}")
        focus = (upload.clip_start_seconds or 0.0, float(search_seconds))
        return selected_stem, searches.get(search_key), focus


@lru_cache(maxsize=36)
def _cached_result_excerpt(path: Path, version: int, start: float, seconds: float) -> bytes:
    return excerpt_file_bytes(path, start, seconds)


def _catalog_stem_excerpt(stem: str, dataset: str, track: str, start_ms: int) -> bytes | None:
    """Decode the selected window using the same playback limits as the result cards."""
    index = get_similarity_index()
    mix = index._mix_path(dataset, track)
    path = index.data_root / "stems" / dataset / track / f"{stem}.flac"
    if mix is None or not mix.is_file() or not path.is_file():
        return None
    duration = catalog_excerpt_seconds(dataset, track, mix, path, config.SEARCH_CLIP_SECONDS)
    if duration <= 0:
        return None
    start = catalog_window_start(mix, path, start_ms / 1000)
    if start is None:
        return None
    return _cached_result_excerpt(path, _file_version(path), start, duration)


def show_result_card(number: int, result: SearchResult) -> None:
    """Show one compact, playable match in the right-hand results window."""
    with st.container(key=f"result_card_{number}"):
        st.html(f'<h3 class="result-title">{number}. {escape(result.title)}</h3>'
                f'<h4 class="artist-heading">{escape(result.display_artist)}</h4>')
        st.caption(
            f"{result.dataset.upper()} · {result.stem.capitalize()} stem · "
            f"stem similarity score {result.similarity:.3f}"
        )
        seconds = result.excerpt_seconds
        if seconds <= 0:
            st.caption("Playback unavailable for this result.")
            return
        start = result.match_start_seconds or 0.0
        try:
            mix_audio = _cached_result_excerpt(result.mix_path, _file_version(result.mix_path), start, seconds)
            stem_audio = _cached_result_excerpt(result.stem_path, _file_version(result.stem_path), start, seconds)
        except Exception:
            st.caption("This preview could not be played.")
            return
        matched_window = result.match_start_seconds is not None
        if matched_window:
            st.caption(f"Matching excerpt starts at {format_crop_time(start)}")
        song = f"{result.title} by {result.display_artist}"
        players = (
            ("mix", "Matching song excerpt" if matched_window else "Song preview",
             f"{song} matching excerpt" if matched_window else f"{song} preview", mix_audio),
            ("stem", f"{result.stem.capitalize()} stem excerpt",
             f"{song} {result.stem} stem excerpt", stem_audio),
        )
        for slot, heading, label, audio in players:
            st.write(heading)
            st.html(
                waveform_player_html(
                    audio,
                    key=f"result_{number}_{result.dataset}_{result.track_id}_{result.stem}_{slot}",
                    media_slot=f"result_{number}_{slot}",
                    label=label, bars=24, compact=True,
                ),
                unsafe_allow_javascript=True,
            )


def show_results_panel(
    upload: UploadedAudio | None,
    selected_stem: str | None = None,
    view: SearchView | None = None,
    *,
    query_window: tuple[float, float] | None = None,
) -> None:
    with st.container(key="results_panel"):
        title = escape(upload.display_title) if upload is not None else ""
        heading = (
            f"Similar to: {title} - {selected_stem.capitalize()}"
            if selected_stem else "Similar sounds"
        )
        st.html('<div class="eyebrow">RESULTS</div>' f'<h2 class="panel-title">{heading}</h2>')
        if selected_stem and upload is not None:
            st.html(f'<h3 class="artist-heading">{escape(upload.display_artist)}</h3>')
        if view is not None and query_window is not None:
            start, duration = query_window
            st.caption(f"Searching {format_crop_time(start)}–{format_crop_time(start + duration)} "
                       "of the selected stem")
        if view is None:
            st.html(EMPTY_MAP)
            return
        results = view.matches
        if not results:
            st.warning("No playable matches were found in the saved index.")
            st.html(EMPTY_MAP)
            return
        map_column, matches_column = st.columns([4.4, 1.7], gap="small")
        with map_column:
            if view.neighborhood:
                show_umap_player(view.neighborhood,
                                 lambda dataset, track, start: _catalog_stem_excerpt(
                                     selected_stem, dataset, track, start))
            else:
                st.html(EMPTY_MAP)
        with matches_column:
            with st.container(key="top_matches_panel"):
                st.html('<h3 class="top-matches-heading">Top 3 matches</h3>')
                for number, result in enumerate(results[:3], 1):
                    show_result_card(number, result)


@st.fragment
def show_workspace(audio_id: str) -> None:
    if st.session_state.pop("refresh_library", False):
        st.rerun()
    upload = st.session_state["audio_uploads"][audio_id]
    song, results = st.columns([1.3, 4.0], gap=None)
    with song:
        selected_stem, found, query_window = show_song_panel(upload, audio_id)
    with results:
        show_results_panel(upload, selected_stem, found, query_window=query_window)
    install_stem_pane_resizer(open_pane=st.session_state.pop("open_stem_pane", False))


def main() -> None:
    if st.query_params.get("view") == "listening-test":
        from dp3.evaluation.listening_ui import show_listening_test

        st.set_page_config(page_title="Listening test", layout="centered")
        show_listening_test()
        return

    st.set_page_config(page_title="Stem Similarity Search", layout="wide")
    st.sidebar.link_button("Open listening test", "?view=listening-test")
    apply_style()

    if not st.session_state.get("audio_uploads_15s_ready"):
        try:
            st.session_state["audio_uploads"] = load_sidebar_library(DATA_ROOT)
        except (OSError, sqlite3.Error) as exc:
            st.warning(f"Could not restore the library: {exc}")
            st.session_state["audio_uploads"] = {}
        st.session_state["audio_uploads_15s_ready"] = True
    uploads: dict[str, UploadedAudio] = st.session_state["audio_uploads"]
    selected_id = st.session_state.get("selected_audio_id")
    if selected_id not in uploads:
        selected_id = None
    st.session_state.pop("refresh_library", None)

    library, workspace = st.columns([1.05, 4.3 if selected_id is None else 5.3], gap=None)
    with library:
        show_library(uploads, selected_id)
    with workspace:
        if selected_id is None:
            show_results_panel(None)
        else:
            show_workspace(selected_id)


if __name__ == "__main__":
    main()
