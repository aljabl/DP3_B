"""Streamlit interface for uploading, separating, and searching music stems."""

from hashlib import sha256
from html import escape
from pathlib import Path

import streamlit as st

from dp3 import config
from dp3.crop_window import crop_window, format_crop_time, waveform_peaks
from dp3.graph import render_query_graph
from dp3.save_audio import (INVALID_TITLE_CHARS, save_and_index_upload,
                            save_query_snippet_and_stems)
from dp3.search import (SimilarityIndex, SearchResult, excerpt_file_bytes,
                        query_descriptors, query_window_descriptors)
from dp3.stem_service import DATA_ROOT, load_or_separate, stem_cache_key, stem_names
from dp3.ui import EMPTY_MAP, apply_style, install_stem_pane_resizer, waveform_player_html
from dp3.window_index import (build_window_index, index_failure_count, index_progress,
                              load_window_index)
from dp3.upload import (
    CLIP_SECONDS,
    CLIP_TOLERANCE_SECONDS,
    AudioUploadError,
    UploadedAudio,
    crop_audio,
    inspect_audio,
    normalize_artist,
    source_audio_for_playback,
    whole_clip_audio,
)


DISPLAY_STEMS = ("vocals", "drums", "bass", "other", "guitar", "piano")


@st.cache_resource
def get_separator(model_name: str):
    """Load Demucs only when an uncached clip needs separation."""
    from dp3.separation import StemSeparator

    return StemSeparator(model_name)


@st.cache_resource
def _load_similarity_index(index_version: tuple[int, ...]) -> SimilarityIndex:
    return SimilarityIndex.load()


def get_similarity_index() -> SimilarityIndex:
    """Reload when the table or saved uploads change."""
    folder = DATA_ROOT / "index"
    version = tuple((folder / name).stat().st_mtime_ns if (folder / name).exists() else 0
                    for name in ("embeddings.npz", "embeddings_index.csv"))
    user_features = DATA_ROOT / "features" / "user_added"
    return _load_similarity_index((*version, user_features.stat().st_mtime_ns if user_features.exists() else 0))


@st.cache_resource
def _cached_window_index(stem: str, database_version: tuple[int, int],
                         base_index_id: int, _base_index: SimilarityIndex) -> SimilarityIndex:
    return load_window_index(_base_index, stem)


def get_window_index(stem: str, base_index: SimilarityIndex) -> SimilarityIndex:
    path = DATA_ROOT / "index" / "windows_15.sqlite3"
    journal = path.with_name(path.name + "-wal")
    version = tuple(file.stat().st_mtime_ns if file.exists() else 0 for file in (path, journal))
    return _cached_window_index(stem, version, id(base_index), base_index)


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
            if abs(upload.duration_seconds - CLIP_SECONDS) <= CLIP_TOLERANCE_SECONDS:
                upload.clip_bytes = whole_clip_audio(upload)
                upload.clip_start_seconds = 0.0
            elif abs(upload.duration_seconds - 15) <= CLIP_TOLERANCE_SECONDS:
                upload.clip_bytes = whole_clip_audio(upload, 15)
                upload.clip_start_seconds = 0.0
                upload.clip_seconds = 15
        except AudioUploadError as exc:
            st.error(f"{file.name}: {exc}")
            continue
        uploads[audio_id] = upload
        added.append(audio_id)
    return added


def _select_audio(audio_id: str) -> None:
    st.session_state["selected_audio_id"] = audio_id
    st.session_state["open_stem_pane"] = True


def _select_stem(clip_key: str, stem: str) -> None:
    st.session_state[f"selected_stem_{clip_key}"] = stem


def display_title(upload: UploadedAudio, audio_id: str) -> str:
    """Use the edited title or source filename throughout the current session."""
    return upload.title or Path(upload.name).stem


def _update_song_metadata(upload: UploadedAudio, audio_id: str) -> None:
    """Apply edits to the metadata used by both disk-save paths."""
    title_key = f"song_title_{audio_id}"
    artist_key = f"song_artist_{audio_id}"
    title = st.session_state[title_key].strip()
    upload.title = title or Path(upload.name).stem
    if not title:
        st.session_state[title_key] = upload.title
    upload.artist = normalize_artist(st.session_state[artist_key])


def _save_selected_snippet(
    upload: UploadedAudio,
    stem_results: dict[str, dict[str, bytes]],
    model_name: str,
) -> Path:
    """Persist a query clip, indexing only library-length selections."""
    if upload.clip_seconds == 15:
        return save_query_snippet_and_stems(
            upload, stem_results, get_separator, model_name=model_name,
        )

    raw_title = upload.title or Path(upload.name).stem
    title = "".join(char for char in raw_title
                    if char not in INVALID_TITLE_CHARS and ord(char) >= 32).strip(" .")
    title = title[:160].rstrip(" .") or "Uploaded song"
    try:
        return save_and_index_upload(
            upload, title, stem_results, get_separator, model_name=model_name,
        )
    except FileExistsError:
        suffix = sha256(model_name.encode() + upload.clip_bytes).hexdigest()[:8]
        return save_and_index_upload(
            upload, f"{title}-{suffix}", stem_results, get_separator,
            model_name=model_name,
        )


def _library_audio(upload: UploadedAudio, audio_id: str) -> tuple[bytes, str]:
    """Use a saved clip or a cached 30-second preview for library playback."""
    if upload.clip_bytes is not None:
        return upload.clip_bytes, "audio/wav"
    if upload.duration_seconds > CLIP_SECONDS + CLIP_TOLERANCE_SECONDS:
        previews: dict[str, bytes] = st.session_state.setdefault("library_previews", {})
        if audio_id not in previews:
            previews[audio_id] = crop_audio(upload, 0.0)
        return previews[audio_id], "audio/wav"
    return source_audio_for_playback(upload)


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

        visible = [
            (audio_id, upload)
            for audio_id, upload in uploads.items()
            if filter_text in display_title(upload, audio_id).casefold()
            or filter_text in upload.display_artist.casefold()
        ]
        with st.container(key="library_song_list"):
            if not uploads:
                st.caption("Your uploaded songs will appear here.")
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
                        minutes, seconds = divmod(round(upload.duration_seconds), 60)
                        st.caption(f"{minutes}:{seconds:02d}")
                    try:
                        audio, audio_format = _library_audio(upload, audio_id)
                    except AudioUploadError as exc:
                        st.caption(f"Preview unavailable: {exc}")
                    else:
                        st.html(
                            waveform_player_html(
                                audio,
                                key=f"library_{audio_id}",
                                label=f"{display_title(upload, audio_id)} by {upload.display_artist} in library",
                                mime_type=audio_format,
                                bars=28,
                                compact=True,
                            ),
                            unsafe_allow_javascript=True,
                        )

        with st.container(key="library_drop"):
            drop_files = st.file_uploader(
                "Upload WAV, MP3, or ALAC audio",
                type=["wav", "mp3", "m4a", "mp4", "caf"],
                accept_multiple_files=True,
                key="upload_drop_zone",
                label_visibility="collapsed",
                help="Choose or drop WAV, MP3, or ALAC files. Crop them to 15 or 30 seconds.",
            )
            st.html('<div class="upload-hint">or drop a clip here<br>WAV, MP3, or ALAC</div>')

        added = add_uploads(uploads, drop_files)
        if added:
            st.session_state["selected_audio_id"] = added[-1]
            st.session_state["open_stem_pane"] = True
            st.rerun()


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

    clip_seconds = st.radio(
        "Crop length", (30, 15),
        index=1 if upload.duration_seconds < CLIP_SECONDS - CLIP_TOLERANCE_SECONDS else 0,
        format_func=lambda seconds: f"{seconds} seconds",
        horizontal=True, key=f"clip_length_{audio_id}",
    )
    if (abs(upload.duration_seconds - clip_seconds) <= CLIP_TOLERANCE_SECONDS
            and (upload.clip_bytes is None or upload.clip_seconds != clip_seconds)):
        try:
            upload.clip_bytes = whole_clip_audio(upload, clip_seconds)
        except AudioUploadError as exc:
            st.error(str(exc))
            return False
        upload.clip_start_seconds = 0.0
        upload.clip_seconds = clip_seconds
    crop_preview = None
    selected_crop_saved = upload.clip_bytes is not None and upload.clip_seconds == clip_seconds
    if upload.duration_seconds > clip_seconds + CLIP_TOLERANCE_SECONDS:
        try:
            waveforms = st.session_state.setdefault("crop_waveforms", {})
            if audio_id not in waveforms:
                waveforms[audio_id] = waveform_peaks(upload)
            start = crop_window(upload, audio_id, waveforms[audio_id], clip_seconds)
            crop_preview = crop_audio(upload, start, clip_seconds)
        except AudioUploadError as exc:
            st.error(str(exc))
            return False
        selected_crop_saved = (
            upload.clip_bytes is not None
            and upload.clip_seconds == clip_seconds
            and upload.clip_start_seconds is not None
            and abs(start - upload.clip_start_seconds) < 0.05
        )

    with st.container(key="mix_player"):
        try:
            if crop_preview or upload.clip_bytes:
                audio, audio_format = crop_preview or upload.clip_bytes, "audio/wav"
            else:
                audio, audio_format = source_audio_for_playback(upload)
        except AudioUploadError as exc:
            st.error(f"Could not play this song: {exc}")
            return False
        st.html(
            waveform_player_html(
                audio,
                key=f"mix_{audio_id}",
                label=f"{display_title(upload, audio_id)} by {upload.display_artist}",
                mime_type=audio_format,
                bars=42,
            ),
            unsafe_allow_javascript=True,
        )

    if upload.duration_seconds < clip_seconds - CLIP_TOLERANCE_SECONDS:
        st.warning(f"This song is shorter than {clip_seconds} seconds. Choose a shorter crop or upload a longer file.")
        return False

    if crop_preview is not None:
        st.caption(
            f"{clip_seconds}-second crop · {format_crop_time(start)}–{format_crop_time(start + clip_seconds)}"
        )
    with st.container(key="crop_actions"):
        crop_action, disk_option = st.columns([1.05, 1.45], gap="small", vertical_alignment="center")
        with crop_action:
            if st.button(f"Save this {clip_seconds}-second crop",
                         key=f"save_crop_{audio_id}_{clip_seconds}",
                         disabled=selected_crop_saved, use_container_width=True):
                upload.clip_bytes = crop_preview
                upload.clip_start_seconds = start
                upload.clip_seconds = clip_seconds
                st.rerun()
        with disk_option:
            st.checkbox("Save snippet and stems to disk",
                        key=f"save_snippet_to_disk_{audio_id}",
                        help="Save the selected clip and its separated stems when you click Separate into stems.")

    model_name = st.selectbox(
        "Demucs model",
        options=tuple(config.SEPARATION_MODELS),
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
    with st.container(key="play_all_action"):
        st.button("▶  Play all", disabled=True, help="Mix playback is coming later.", use_container_width=True)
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
        save_to_disk = bool(st.session_state.get(f"save_snippet_to_disk_{audio_id}", False))
        disk_saves: dict[str, str] = st.session_state.setdefault("disk_saved_clips", {})
        needs_action = stems is None or (save_to_disk and clip_key not in disk_saves)
        if needs_action:
            label = (f"Separate into {len(stem_names(model_name))} stems"
                     if stems is None else "Save separated snippet and stems")
            if st.button(label,
                         key=f"separate_{audio_id}", use_container_width=True):
                with st.spinner("Separating and saving stems..." if save_to_disk
                                else "Checking cached stems and running Demucs if needed..."):
                    try:
                        if save_to_disk:
                            saved_path = _save_selected_snippet(upload, stem_results, model_name)
                            disk_saves[clip_key] = str(saved_path)
                            st.session_state[f"disk_save_notice_{clip_key}"] = (
                                f"Saved {upload.clip_seconds}-second snippet and "
                                f"{len(stem_names(model_name))} stems to disk."
                            )
                        else:
                            load_or_separate(upload, stem_results, get_separator,
                                             model_name=model_name)
                    except FileExistsError:
                        st.error("This snippet is already saved. Rename the source file to save another copy.")
                    except Exception as exc:
                        st.error(f"Could not separate or save this clip: {exc}")
                    else:
                        st.rerun()
            if stems is None:
                return None, None, None

        st.html('<div class="separated-status">Separated ✓</div>')
        if notice := st.session_state.pop(f"disk_save_notice_{clip_key}", None):
            st.success(notice)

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
            if search_seconds == 15:
                try:
                    base_index = get_similarity_index()
                    complete, total = index_progress(base_index)
                    ready = complete == total
                    if ready and (failed := index_failure_count(base_index)):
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
            search_key = (clip_key, selected_stem, all_stems, search_seconds)
            with action:
                if st.button("⌕  Find similar", key=f"search_button_{clip_key}",
                             use_container_width=True, disabled=not ready):
                    with st.spinner("Extracting stem features and searching the index..."):
                        try:
                            if search_seconds == 15:
                                query = query_window_descriptors(
                                    upload.clip_bytes, stems[selected_stem],
                                    selected_stem, 0.0,
                                )
                            else:
                                query = query_descriptors(
                                    upload.clip_bytes, stems[selected_stem], selected_stem,
                                )
                            index = (get_window_index(selected_stem, base_index)
                                     if search_seconds == 15 else get_similarity_index())
                            searches[search_key] = index.search(
                                selected_stem, query, upload=upload, limit=500,
                                all_stems=all_stems,
                                distinct_songs=True,
                            )
                        except Exception as exc:
                            st.error(f"Could not search this stem: {exc}")
        focus = (upload.clip_start_seconds or 0.0, 15.0) if search_seconds == 15 else None
        return selected_stem, searches.get(search_key), focus


def show_result_card(number: int, result: SearchResult) -> None:
    """Show one compact, playable match in the right-hand results window."""
    with st.container(key=f"result_card_{number}"):
        st.html(f'<h3 class="result-title">{number}. {escape(result.title)}</h3>'
                f'<h4 class="artist-heading">{escape(result.display_artist)}</h4>')
        st.caption(
            f"{result.dataset.upper()} · {result.stem.capitalize()} stem · "
            f"stem similarity score {result.similarity:.3f}"
        )
        matched_window = result.match_start_seconds is not None
        if matched_window:
            start = result.match_start_seconds
            end = start + result.match_duration_seconds
            st.caption(f"Best matching window in saved clip: "
                       f"{format_crop_time(start)}–{format_crop_time(end)}")
            mix_audio = excerpt_file_bytes(result.mix_path, start)
            stem_audio = excerpt_file_bytes(result.stem_path, start)
            mix_format = stem_format = "audio/wav"
            st.write("Matching song excerpt")
        else:
            mix_audio = result.mix_path.read_bytes()
            stem_audio = result.stem_path.read_bytes()
            mix_format = "audio/mpeg" if result.mix_path.suffix.lower() == ".mp3" else "audio/wav"
            stem_format = "audio/flac"
            st.write("Full song")
        st.html(
            waveform_player_html(
                mix_audio,
                key=f"result_{number}_{result.dataset}_{result.track_id}_mix",
                label=(f"{result.title} by {result.display_artist} matching excerpt"
                       if matched_window else
                       f"{result.title} by {result.display_artist} full song"),
                mime_type=mix_format,
                bars=24,
                compact=True,
            ),
            unsafe_allow_javascript=True,
        )
        st.write(f"{result.stem.capitalize()} stem" + (" excerpt" if matched_window else ""))
        st.html(
            waveform_player_html(
                stem_audio,
                key=f"result_{number}_{result.dataset}_{result.track_id}_{result.stem}",
                label=(f"{result.title} by {result.display_artist} {result.stem} "
                       f"stem{' excerpt' if matched_window else ''}"),
                mime_type=stem_format,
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


def main() -> None:
    st.set_page_config(page_title="Stem Similarity Search", layout="wide")
    apply_style()

    uploads: dict[str, UploadedAudio] = st.session_state.setdefault("audio_uploads", {})
    selected_id = st.session_state.get("selected_audio_id")
    if selected_id not in uploads:
        selected_id = None

    if selected_id is None:
        library, results = st.columns([1.05, 4.3], gap=None)
        with library:
            show_library(uploads, selected_id)
        with results:
            show_results_panel(None)
        return

    library, song, results = st.columns([1.05, 1.3, 4.0], gap=None)
    with library:
        show_library(uploads, selected_id)
    with song:
        selected_stem, found, query_window = show_song_panel(uploads[selected_id], selected_id)
    with results:
        show_results_panel(uploads[selected_id], selected_stem, found,
                           audio_id=selected_id, query_window=query_window)
    install_stem_pane_resizer(open_pane=st.session_state.pop("open_stem_pane", False))


if __name__ == "__main__":
    main()
