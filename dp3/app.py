"""Streamlit interface for uploading, separating, and searching music stems."""

from contextlib import closing
from functools import lru_cache
from hashlib import sha256
from html import escape
from pathlib import Path
import sqlite3

import streamlit as st

from dp3 import config
from dp3.crop_window import crop_window, format_crop_time, waveform_peaks
from dp3.graph import render_query_graph
from dp3.library import SnippetAlreadySaved, catalog_path, correct_song_artist
from dp3.save_audio import save_and_index_upload
from dp3.search import (SimilarityIndex, SearchResult, excerpt_file_bytes,
                        query_descriptors, query_window_descriptors)
from dp3.sidebar_library import load_sidebar_library, save_sidebar_clip
from dp3.stem_service import DATA_ROOT, load_cached_stems, load_or_separate, stem_cache_key, stem_names
from dp3.ui import EMPTY_MAP, apply_style, install_stem_pane_resizer, waveform_player_html
from dp3.window_index import (build_window_index, index_failure_count, index_progress,
                              load_window_index, window_index_path)
from dp3.upload import (
    CLIP_SECONDS,
    CLIP_TOLERANCE_SECONDS,
    AudioUploadError,
    UploadedAudio,
    crop_audio,
    inspect_audio,
    normalize_artist,
    whole_clip_audio,
)


DISPLAY_STEMS = ("vocals", "drums", "bass", "other", "guitar", "piano")


@st.cache_resource
def get_separator(model_name: str):
    """Load Demucs only when an uncached clip needs separation."""
    from dp3.separation import StemSeparator

    return StemSeparator(model_name)


@st.cache_resource
def _load_similarity_index(index_version: tuple[int | str, ...]) -> SimilarityIndex:
    return SimilarityIndex.load()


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
    return _load_similarity_index((*version, *library_version))


@st.cache_resource
def _cached_window_index(stem: str | None, seconds: int, database_version: tuple[int, int],
                         base_index_id: int, _base_index: SimilarityIndex) -> SimilarityIndex:
    return load_window_index(_base_index, stem, seconds)


def get_window_index(stem: str | None, base_index: SimilarityIndex, seconds: int) -> SimilarityIndex:
    return _cached_window_index(stem, seconds, _window_version(base_index, seconds), id(base_index), base_index)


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


def add_uploads(uploads: dict[str, UploadedAudio], files: list) -> list[str]:
    """Copy newly uploaded files into the current session's memory."""
    added = []
    for file in files:
        data = file.getvalue()
        audio_id = sha256(data).hexdigest()
        previous = uploads.get(audio_id)
        if previous is not None and previous.original_clip_start is None:
            continue
        try:
            upload = inspect_audio(file.name, data)
            if upload.duration_seconds <= CLIP_SECONDS:
                upload.clip_bytes = whole_clip_audio(upload, None)
                upload.clip_start_seconds = 0.0
                if abs(upload.duration_seconds - 15) <= CLIP_TOLERANCE_SECONDS:
                    upload.clip_seconds = 15
        except AudioUploadError as exc:
            st.error(f"{file.name}: {exc}")
            continue
        if previous is not None:
            upload.title, upload.artist = previous.title, previous.artist
            upload.clip_bytes = previous.clip_bytes
            upload.clip_seconds = previous.clip_seconds
            upload.clip_start_seconds = previous.original_clip_start + (previous.clip_start_seconds or 0.0)
        elif upload.clip_bytes is not None:
            indexed = next((key for key, item in uploads.items()
                            if key.startswith("saved_") and item.clip_seconds == upload.clip_seconds
                            and item.clip_bytes == upload.clip_bytes), None)
            if indexed is not None:
                saved = uploads.pop(indexed)
                upload.title, upload.artist = saved.title, saved.artist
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


def display_title(upload: UploadedAudio, audio_id: str) -> str:
    """Use the edited title or source filename throughout the current session."""
    return upload.title or Path(upload.name).stem


def _keep_library_clip(upload: UploadedAudio, audio_id: str) -> None:
    try:
        save_sidebar_clip(DATA_ROOT, audio_id, upload)
    except (OSError, sqlite3.Error) as exc:
        st.warning(f"Could not keep this clip for the next restart: {exc}")


def _update_song_metadata(upload: UploadedAudio, audio_id: str) -> None:
    """Apply edits to the metadata used by both disk-save paths."""
    title_key = f"song_title_{audio_id}"
    artist_key = f"song_artist_{audio_id}"
    title = st.session_state[title_key].strip()
    upload.title = title or Path(upload.name).stem
    if not title:
        st.session_state[title_key] = upload.title
    upload.artist = normalize_artist(st.session_state[artist_key])
    _keep_library_clip(upload, audio_id)
    st.session_state["refresh_library"] = True


def _save_selected_snippet(
    upload: UploadedAudio,
    stem_results: dict[str, dict[str, bytes]],
    model_name: str,
) -> Path:
    """Persist a query clip and its search features."""
    title = upload.title or Path(upload.name).stem
    return save_and_index_upload(
        upload, title, stem_results, get_separator, model_name=model_name,
    )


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
            if filter_text in display_title(upload, audio_id).casefold()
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
                            display_title(upload, audio_id),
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
                            label=f"{display_title(upload, audio_id)} by {upload.display_artist} in library",
                            mime_type="audio/wav",
                            bars=28,
                            compact=True,
                        ),
                        unsafe_allow_javascript=True,
                    )

        with st.container(key="library_drop"):
            st.file_uploader(
                "Upload WAV, MP3, or ALAC audio",
                type=["wav", "mp3", "m4a", "mp4", "caf"],
                accept_multiple_files=True,
                key="upload_drop_zone",
                on_change=_accept_uploads,
                label_visibility="collapsed",
                help="Clips up to 30 seconds go straight to the library. Crop longer uploads first.",
            )
            st.html('<div class="upload-hint">or drop a clip here<br>WAV, MP3, or ALAC</div>')
            for audio_id, upload in uploads.items():
                if upload.clip_bytes is None and audio_id != selected_id:
                    st.button(f"Crop {display_title(upload, audio_id)}", key=f"crop_upload_{audio_id}",
                              on_click=_select_audio, args=(audio_id,), type="tertiary")

def show_song_audio(upload: UploadedAudio, audio_id: str) -> bool:
    """Render playback and return whether the selected crop is saved."""
    title_key = f"song_title_{audio_id}"
    artist_key = f"song_artist_{audio_id}"
    st.session_state.setdefault(title_key, display_title(upload, audio_id))
    st.session_state.setdefault(artist_key, upload.artist or "")
    st.html('<div class="eyebrow">SONG</div>')
    st.text_input("Song title", key=title_key, label_visibility="collapsed",
                  on_change=_update_song_metadata, args=(upload, audio_id))
    st.text_input("Artist", key=artist_key, label_visibility="collapsed",
                  placeholder="Unknown Artist", on_change=_update_song_metadata,
                  args=(upload, audio_id))

    clip_seconds = CLIP_SECONDS
    if upload.duration_seconds >= 15 - CLIP_TOLERANCE_SECONDS:
        default_seconds = upload.clip_seconds if upload.clip_bytes is not None else (
            15 if upload.duration_seconds <= 15 + CLIP_TOLERANCE_SECONDS else CLIP_SECONDS
        )
        clip_seconds = st.radio(
            "Crop length", (CLIP_SECONDS, 15),
            index=1 if default_seconds == 15 else 0,
            format_func=lambda seconds: f"{seconds} seconds",
            horizontal=True, key=f"clip_length_{audio_id}",
        )
    crop_limit = CLIP_SECONDS if clip_seconds == CLIP_SECONDS else 15 + CLIP_TOLERANCE_SECONDS
    requires_crop = upload.duration_seconds > crop_limit
    if not requires_crop and (upload.clip_bytes is None or upload.clip_seconds != clip_seconds):
        try:
            upload.clip_bytes = whole_clip_audio(upload, None)
        except AudioUploadError as exc:
            st.error(str(exc))
            return False
        upload.clip_start_seconds = 0.0
        upload.clip_seconds = clip_seconds
        _keep_library_clip(upload, audio_id)
        st.rerun()
    crop_preview = None
    selected_crop_saved = upload.clip_bytes is not None and upload.clip_seconds == clip_seconds
    if requires_crop:
        try:
            waveforms = st.session_state.setdefault("crop_waveforms", {})
            if audio_id not in waveforms:
                waveforms[audio_id] = waveform_peaks(upload)
            start = crop_window(upload, audio_id, waveforms[audio_id], clip_seconds)
            selected_crop_saved = (
                upload.clip_bytes is not None
                and upload.clip_seconds == clip_seconds
                and upload.clip_start_seconds is not None
                and round(start * upload.sample_rate) == round(upload.clip_start_seconds * upload.sample_rate)
            )
            if selected_crop_saved:
                crop_preview = upload.clip_bytes
            else:
                key = (audio_id, id(upload.source_bytes), round(start * upload.sample_rate), clip_seconds)
                previous = st.session_state.get("crop_preview")
                if previous is None or previous[0] != key:
                    previous = key, crop_audio(upload, start, clip_seconds)
                    st.session_state["crop_preview"] = previous
                crop_preview = previous[1]
        except AudioUploadError as exc:
            st.error(str(exc))
            return False

    with st.container(key="mix_player"):
        st.html(
            waveform_player_html(
                crop_preview or upload.clip_bytes,
                key=f"mix_{audio_id}",
                label=f"{display_title(upload, audio_id)} by {upload.display_artist}",
                mime_type="audio/wav",
                bars=42,
            ),
            unsafe_allow_javascript=True,
        )

    if crop_preview is not None:
        st.caption(
            f"{clip_seconds}-second crop · {format_crop_time(start)}–{format_crop_time(start + clip_seconds)}"
        )
    if requires_crop and not selected_crop_saved:
        with st.container(key="crop_actions"):
            if st.button(f"Save this {clip_seconds}-second crop",
                         key=f"save_crop_{audio_id}_{clip_seconds}",
                         use_container_width=True):
                upload.clip_bytes = crop_preview
                upload.clip_start_seconds = start
                upload.clip_seconds = clip_seconds
                _keep_library_clip(upload, audio_id)
                st.rerun()

    models = tuple(config.SEPARATION_MODELS)
    default_model = upload.saved_model_name
    if default_model is None and upload.original_clip_start is not None and upload.clip_bytes is not None:
        four_key = stem_cache_key(upload, "htdemucs")
        if (DATA_ROOT / "stems" / "uploads" / four_key).is_dir():
            default_model = "htdemucs"
    st.selectbox(
        "Demucs model",
        options=models,
        index=models.index(default_model) if default_model else 0,
        format_func=lambda model: f"{len(stem_names(model))} stems ({model})",
        key=f"demucs_model_{audio_id}",
        help="The 4-stem model provides vocals, drums, bass, and other. "
             "The 6-stem model also provides guitar and piano.",
    )
    return selected_crop_saved


def show_stems(stems: dict[str, bytes], clip_key: str) -> str | None:
    """Show the selected model's stems with on-demand playback."""
    selected = st.session_state.get(f"selected_stem_{clip_key}")
    st.html('<div class="eyebrow stems-heading">STEMS</div>')

    for stem in DISPLAY_STEMS:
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


def show_song_panel(upload: UploadedAudio, audio_id: str) -> tuple[
    str | None, list[SearchResult] | None, tuple[float, float] | None,
]:
    with st.container(key="song_panel", gap="xxsmall"):
        if not show_song_audio(upload, audio_id):
            return None, None, None

        model_name = st.session_state[f"demucs_model_{audio_id}"]
        clip_key = stem_cache_key(upload, model_name)
        stem_results: dict[str, dict[str, bytes]] = st.session_state.setdefault("stem_results", {})
        stems = stem_results.get(clip_key)
        checked = st.session_state.setdefault("checked_stem_cache", set())
        if upload.original_clip_start is not None and stems is None and clip_key not in checked:
            stems = load_cached_stems(upload, stem_results, data_root=DATA_ROOT, model_name=model_name)
            checked.add(clip_key)
        disk_saves = st.session_state.setdefault("disk_saved_clips", {})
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
            should_save = save_to_disk and save_key not in disk_saves
            with separate:
                clicked = st.button(
                    f"Separate into {len(stem_names(model_name))} stems",
                    key=f"separate_{audio_id}", use_container_width=True,
                    disabled=stems is not None and not should_save,
                )
        if clicked:
            with st.spinner("Separating and saving stems..." if should_save
                            else "Checking cached stems and running Demucs if needed..."):
                try:
                    if should_save:
                        saved_path = _save_selected_snippet(upload, stem_results, model_name)
                        disk_saves[save_key] = str(saved_path)
                        st.session_state[f"disk_save_notice_{clip_key}"] = (
                            "Saved the snippet and stems to disk for similarity search."
                        )
                    else:
                        load_or_separate(upload, stem_results, get_separator, model_name=model_name)
                except SnippetAlreadySaved as exc:
                    disk_saves[save_key] = str(exc.snippet.audio_file)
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
        if stems is None:
            return None, None, None

        st.html('<div class="separated-status">Separated ✓</div>')
        selected_stem = show_stems(stems, clip_key)
        if selected_stem is None:
            return None, None, None
        searches: dict[tuple, list[SearchResult]] = st.session_state.setdefault(
            "search_results", {}
        )
        with st.container(key="search_action", gap="small"):
            st.html(
                '<div class="selected-label">Selected stem</div>'
                f'<div class="selected-name">{selected_stem.capitalize()}</div>'
            )
            search_seconds = upload.clip_seconds
            ready = True
            base_index = None
            use_windows = search_seconds == 15
            if search_seconds == 15:
                try:
                    base_index = get_similarity_index()
                    complete, total, failed = _index_status(base_index, search_seconds)
                    ready = complete == total
                    if ready and failed:
                        st.warning(f"{failed} saved songs could not be decoded for 15-second search.")
                except Exception as exc:
                    st.error(f"Could not check the 15-second index: {exc}")
                    ready = False
                if not ready and base_index is not None:
                    st.info(f"15-second windows indexed for {complete} of {total} songs. "
                            "Build the index once to search the full library.")
                    if st.button("Build or resume 15-second index", key=f"build_windows_{clip_key}"):
                        bar = st.progress(complete / max(total, 1))
                        def update(done: int, count: int, track: str) -> None:
                            bar.progress(done / max(count, 1), text=f"Indexing {done}/{count} songs")
                        with st.spinner("Extracting saved stem windows; this may take a long time..."):
                            build_window_index(base_index, workers=4, progress=update)
                        st.rerun()
            elif window_index_path(DATA_ROOT, search_seconds).is_file():
                try:
                    base_index = get_similarity_index()
                    complete, total, failed = _index_status(base_index, search_seconds)
                    use_windows = complete == total and total > 0
                    if use_windows and failed:
                        st.warning(f"{failed} saved songs could not be decoded for 30-second search.")
                except Exception as exc:
                    st.warning(f"Could not check the 30-second index: {exc}")
            if search_seconds == 30 and not use_windows:
                st.caption("Using fixed previews while the offline 30-second index is incomplete.")
            action, scope = st.columns([1, 1.15], gap="small", vertical_alignment="center")
            with scope:
                all_stems = st.checkbox(
                    "Search all stem types",
                    key=f"search_all_stems_{clip_key}",
                    help="Include every stem type available in the saved search index.",
                    persist_state="session",
                    wrap=True,
                    disabled=search_seconds == 15,
                )
            all_stems = all_stems if search_seconds == 30 else False
            search_key = (clip_key, selected_stem, all_stems, search_seconds, use_windows)
            with action:
                if st.button("⌕  Find similar", key=f"search_button_{clip_key}",
                             use_container_width=True, disabled=not ready):
                    with st.spinner("Extracting stem features and searching the index..."):
                        try:
                            if use_windows:
                                query = query_window_descriptors(
                                    upload.clip_bytes, stems[selected_stem],
                                    selected_stem, 0.0, min(search_seconds, upload.duration_seconds),
                                )
                                index = get_window_index(
                                    None if all_stems else selected_stem, base_index, search_seconds,
                                )
                            else:
                                query = query_descriptors(
                                    upload.clip_bytes, stems[selected_stem], selected_stem,
                                )
                                index = base_index if base_index is not None else get_similarity_index()
                            searches[search_key] = index.search(
                                selected_stem, query, upload=upload, limit=500,
                                all_stems=all_stems,
                                distinct_songs=True,
                            )
                        except Exception as exc:
                            st.error(f"Could not search this stem: {exc}")
        focus = (upload.clip_start_seconds or 0.0, 15.0) if search_seconds == 15 else None
        return selected_stem, searches.get(search_key), focus


@lru_cache(maxsize=36)
def _cached_result_excerpt(path: Path, version: int, start: float, seconds: float) -> bytes:
    return excerpt_file_bytes(path, start, seconds)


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
        st.write("Matching song excerpt" if matched_window else "Song preview")
        st.html(
            waveform_player_html(
                mix_audio,
                key=f"result_{number}_{result.dataset}_{result.track_id}_mix",
                media_slot=f"result_{number}_mix",
                label=(f"{result.title} by {result.display_artist} matching excerpt"
                       if matched_window else
                       f"{result.title} by {result.display_artist} preview"),
                mime_type="audio/wav",
                bars=24,
                compact=True,
            ),
            unsafe_allow_javascript=True,
        )
        st.write(f"{result.stem.capitalize()} stem excerpt")
        st.html(
            waveform_player_html(
                stem_audio,
                key=f"result_{number}_{result.dataset}_{result.track_id}_{result.stem}",
                media_slot=f"result_{number}_stem",
                label=f"{result.title} by {result.display_artist} {result.stem} stem excerpt",
                mime_type="audio/wav",
                bars=24,
                compact=True,
            ),
            unsafe_allow_javascript=True,
        )


def show_results_panel(
    upload: UploadedAudio | None,
    selected_stem: str | None = None,
    results: list[SearchResult] | None = None,
    *,
    audio_id: str | None = None,
    query_window: tuple[float, float] | None = None,
) -> None:
    with st.container(key="results_panel"):
        title = escape(display_title(upload, audio_id)) if upload is not None and audio_id else ""
        heading = (
            f"Similar to: {title} - {selected_stem.capitalize()}"
            if selected_stem else "Similar sounds"
        )
        st.html('<div class="eyebrow">RESULTS</div>' f'<h2 class="panel-title">{heading}</h2>')
        if selected_stem and upload is not None:
            st.html(f'<h3 class="artist-heading">{escape(upload.display_artist)}</h3>')
        if results is not None and query_window is not None:
            start, duration = query_window
            st.caption(f"Searching {format_crop_time(start)}–{format_crop_time(start + duration)} "
                       "of the selected stem")
        if results is None:
            st.html(EMPTY_MAP)
            return
        if not results:
            st.warning("No playable matches were found in the saved index.")
            return
        graph_column, matches_column = st.columns([4.4, 1.7], gap="small")
        with graph_column:
            st.html(render_query_graph(
                display_title(upload, audio_id), upload.display_artist, selected_stem, results,
            ))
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
        show_results_panel(upload, selected_stem, found, audio_id=audio_id, query_window=query_window)
    install_stem_pane_resizer(open_pane=st.session_state.pop("open_stem_pane", False))


def main() -> None:
    st.set_page_config(page_title="Stem Similarity Search", layout="wide")
    apply_style()

    if "audio_uploads" not in st.session_state:
        try:
            st.session_state["audio_uploads"] = load_sidebar_library(DATA_ROOT)
        except (OSError, sqlite3.Error) as exc:
            st.warning(f"Could not restore the library: {exc}")
            st.session_state["audio_uploads"] = {}
    uploads: dict[str, UploadedAudio] = st.session_state["audio_uploads"]
    selected_id = st.session_state.get("selected_audio_id")
    if selected_id not in uploads:
        selected_id = None
    st.session_state.pop("refresh_library", None)

    if selected_id is None:
        library, results = st.columns([1.05, 4.3], gap=None)
        with library:
            show_library(uploads, selected_id)
        with results:
            show_results_panel(None)
        return

    library, workspace = st.columns([1.05, 5.3], gap=None)
    with library:
        show_library(uploads, selected_id)
    with workspace:
        show_workspace(selected_id)


if __name__ == "__main__":
    main()
