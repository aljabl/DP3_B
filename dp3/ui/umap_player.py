"""Streamlit component for inspecting and playing catalog dots."""

from collections.abc import Callable
from hashlib import sha256

import streamlit as st

from .widgets import audio_media_url
from .umap_view import CatalogMap


_PLAYER = st.components.v2.component(
    "dp3.umap_player",
    html="""
      <div class="umap-map-slot"></div>
      <div class="umap-playback">
        <span role="status" hidden></span>
        <audio controls preload="none" aria-label="Catalog stem excerpt" hidden></audio>
      </div>
    """,
    isolate_styles=False,
    js="""
export default function ({ parentElement, data, setStateValue }) {
  const root = parentElement.querySelector(".umap-map-slot");
  const player = parentElement.querySelector(".umap-playback");
  const audio = player.querySelector("audio");
  const status = player.querySelector("[role=status]");

  function message(text) {
    status.textContent = text;
    status.hidden = !text;
  }

  function clearAudio() {
    audio.pause();
    audio.removeAttribute("src");
    audio.load();
    audio.hidden = true;
  }

  if (root.dataset.mapId !== data.mapId) {
    clearAudio();
    message("");
    // Only the server's HTML renderer supplies markup. It escapes catalog labels.
    root.innerHTML = data.html;
    root.dataset.mapId = data.mapId;
    root.selection = { pending: null, applied: null, dot: null };
  }

  const state = root.selection;
  const map = root.querySelector(".umap-canvas");
  const details = root.querySelector(".umap-details");
  const dots = Array.from(map.querySelectorAll(".umap-dot"));
  let tabStop = map.querySelector('.umap-dot[tabindex="0"]');

  function show(dot) {
    details.textContent = dot?.getAttribute("aria-label") ||
      "Hover for details or select a gray dot to play its stem.";
  }

  function setTabStop(dot) {
    if (tabStop) tabStop.tabIndex = -1;
    dot.tabIndex = 0;
    tabStop = dot;
  }

  map.onpointerover = event => show(event.target.closest(".umap-dot") || state.dot);
  map.onpointerleave = () => show(state.dot);
  map.onfocusin = event => show(event.target);
  map.onfocusout = () => show(state.dot);
  map.onkeydown = event => {
    if (!dots.includes(event.target)) return;
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    if (step === undefined) return;
    event.preventDefault();
    const next = dots[(dots.indexOf(event.target) + step + dots.length) % dots.length];
    setTabStop(next);
    next.focus();
  };

  function play() {
    audio.play().catch(error => {
      if (error.name === "NotAllowedError") message("Press Play to hear this stem.");
    });
  }

  map.onclick = event => {
    const dot = event.target.closest(".umap-dot");
    if (!dot) return;
    setTabStop(dot);
    show(dot);
    if (state.dot === dot && audio.hasAttribute("src")) {
      if (audio.paused) play();
      else audio.pause();
      return;
    }
    state.dot?.setAttribute("aria-pressed", "false");
    state.dot = dot;
    dot.setAttribute("aria-pressed", "true");
    clearAudio();
    message("Loading stem excerpt…");
    state.pending = Math.max(Date.now(), (state.pending || 0) + 1);
    setStateValue("play", { mapId: data.mapId, point: Number(dot.dataset.point), request: state.pending });
  };

  audio.onplay = () => {
    message("");
    document.querySelectorAll(".wave-player audio, .umap-playback audio").forEach(other => {
      if (other !== audio) other.pause();
    });
  };
  audio.onerror = () => message("This stem excerpt could not be played.");

  const response = data.playback;
  if (response && response.request === state.pending && response.request !== state.applied) {
    state.applied = response.request;
    message(response.message || "");
    if (response.url) {
      audio.src = response.url;
      audio.hidden = false;
      play();
    }
  }

  return () => requestAnimationFrame(() => {
    if (!audio.isConnected) audio.pause();
  });
}
""",
)


def show_umap_player(catalog: CatalogMap,
                     load_excerpt: Callable[[str, str, int], bytes | None]) -> None:
    """Serve audio only for a dot selected on the current map."""
    key = "umap_catalog_player"
    map_id = sha256(catalog.html.encode()).hexdigest()
    selection = st.session_state.get(key, {}).get("play")
    playback = None
    if isinstance(selection, dict) and selection.get("mapId") == map_id:
        point = selection.get("point")
        request = selection.get("request")
        window = catalog.windows.get(point) if type(point) is int else None
        if window is not None and type(request) is int:
            playback = {"request": request}
            try:
                audio = load_excerpt(*window)
                if audio is None:
                    playback["message"] = "Playback is unavailable for this catalog excerpt."
                else:
                    playback["url"] = audio_media_url(audio, key)
            except (OSError, ValueError, RuntimeError):
                playback["message"] = "This stem excerpt could not be played."
    _PLAYER(data={"html": catalog.html, "mapId": map_id, "playback": playback},
            key=key, on_play_change=lambda: None)
