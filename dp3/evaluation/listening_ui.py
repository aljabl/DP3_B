"""Blind listening-test window for the PREVIEWS study."""

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import streamlit as st

from dp3.evaluation.listening_study import (CONFIDENCE, SESSION_COUNT, export_csv, playback,
                                 read_trials, record_choice)
from dp3.library.stem_service import DATA_ROOT


@st.cache_data(max_entries=48, show_spinner=False)
def _audio(root: Path, track: str, stem: str, start: int) -> bytes:
    return playback(root, track, stem, start)


def _prepare():
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    with st.status("Preparing the PREVIEWS trials…", expanded=True) as status:
        progress = st.empty()
        with subprocess.Popen(
            [sys.executable, "-m", "dp3.evaluation.listening_study"],
            cwd=DATA_ROOT.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, env=environment,
        ) as process:
            for line in process.stdout:
                progress.code(line.strip(), language=None)
        if process.returncode != 0:
            status.update(label="Trial preparation failed", state="error")
            return
        status.update(label="Trials ready", state="complete")
    st.rerun()


def show_listening_test():
    st.title("Listening test")
    st.caption("PREVIEWS · 15-second search windows · 10-second playback")
    st.write("Listen to X, A, and B. Choose the candidate that sounds most similar to X overall, "
             "then rate your confidence. You can replay any clip.")
    try:
        trials = read_trials(DATA_ROOT)
    except (OSError, sqlite3.Error) as exc:
        st.error(f"Could not open the study. {exc}")
        return

    if not trials:
        st.info("Prepare the study once to compare all three algorithms on the same PREVIEWS windows.")
        if st.button("Prepare listening test", type="primary"):
            _prepare()
        return

    remaining = [trial for trial in trials if trial["choice"] is None]
    if not remaining:
        differences = sum(trial["choice"] != "tie" for trial in trials)
        st.success(f"All five sessions are complete. Saved {differences} listening judgments.")
        st.download_button("Download results CSV", export_csv(trials),
                           file_name="previews_listening_results.csv", mime="text/csv")
        return

    done = len(trials) - len(remaining)
    st.progress(done / len(trials), text=f"{done} of {len(trials)} trials complete")
    sessions = list(range(1, SESSION_COUNT + 1))
    session = st.radio("Session", sessions, horizontal=True, index=remaining[0]["session"] - 1,
                       format_func=lambda number: f"Session {number}")
    group = [trial for trial in trials if trial["session"] == session]
    trial = next((item for item in group if item["choice"] is None), None)
    if trial is None:
        st.success(f"Session {session} is complete. Select another session when you’re ready.")
        return

    number = sum(item["choice"] is not None for item in group) + 1
    st.subheader(f"Trial {number} of {len(group)} · {trial['stem'].capitalize()}")
    try:
        audio = [_audio(DATA_ROOT, trial[f"{clip}_track"], trial["stem"], trial[f"{clip}_start"])
                 for clip in ("anchor", "a", "b")]
    except (OSError, RuntimeError, ValueError):
        st.error("One of the saved excerpts could not be played.")
        return
    st.write("**X · Reference**")
    st.audio(audio[0], format="audio/wav")
    for label, column, sample in zip(("A", "B"), st.columns(2), audio[1:]):
        with column:
            st.write(f"**{label}**")
            st.audio(sample, format="audio/wav")

    with st.form(f"answer_{trial['id']}"):
        choice = st.radio("Which candidate sounds more similar to X?", ("A", "B"), index=None,
                          horizontal=True)
        confidence = st.radio("Confidence", CONFIDENCE, index=None, horizontal=True)
        submitted = st.form_submit_button("Save and continue", type="primary")
    if submitted:
        try:
            record_choice(DATA_ROOT, trial["id"], choice, confidence)
        except ValueError as exc:
            st.warning(str(exc))
        except (OSError, sqlite3.Error) as exc:
            st.error(f"Could not save your response. {exc}")
        else:
            st.rerun()


if __name__ == "__main__":
    st.set_page_config(page_title="Listening test", layout="centered")
    show_listening_test()
