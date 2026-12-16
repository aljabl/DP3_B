# DP3 - Component-Aware Browsing of Music

**Alexandra Blais**

---

## Run the interface

Install the interface dependency with `py -m pip install -r requirements-app.txt`,
then start the app from this directory with `py stem_similarity_search.py`.
On macOS or Linux, use `python3` in place of `py`.
The interface keeps uploaded WAV, MP3, and ALAC files (`.m4a`, `.mp4`, or
`.caf`) in session memory and keeps saved library clips across restarts.
Trim new uploads to **15 seconds** before adding them to the app. Accepted
snippets go straight to the library and are ready to play or separate.
The sidebar opens older, longer saved clips using their first 15 seconds.
Search can use other 15-second windows from those same files.
To add the clip and stems to similarity search, check **Save snippet and stems
to disk** beside **Separate into 4 stems**, then click that button.
The app reads an artist from the audio file's metadata when available and shows
**Unknown Artist** otherwise. Edit **Song title** and **Artist** in the song
panel before saving. The saved title and artist appear with search results.
The app uses **htdemucs** to separate vocals, drums, bass, and other.
The app matches saved songs by title and artist. If it finds a single
uncredited match, it can fill in the artist. Saving a 15-second snippet that
the song already has keeps the existing audio, stems, and features.

New audio is stored under `data/audio/user_added/<title>/<artist>/15s/`.
Uncredited songs use `Unknown Artist`.
To correct an existing artist credit, upload the same snippet with the corrected
artist, select disk saving, and click **Separate into 4 stems**. When the app
finds the saved audio, click **Correct saved artist to …** to move all saved lengths.
New 15-second snippets are saved as WAV for playback and search results.
Saving stores the four stems under
`data/stems/user_added/` and their descriptors under `data/features/user_added/`.
The search index reads those descriptors so the clip can appear in later searches.
If separation or feature extraction fails, the save is cancelled. Existing
filenames are never overwritten.
The app imports older saved clips on the next disk save. To migrate them
directly, run `python3 -m dp3.maintenance.migrate_library` from this directory.
Run `python3 build.py --dataset user_added --stage all` to repair missing
library stems, refresh features, and update the existing 15-second window index.
Use `--stage separate` to rebuild stems alone.
For audio separation, the app checks its session memory and matching stems in
`data/stems/` before running Demucs. Selecting a restored library clip loads
its saved or cached stems automatically. Four-stem results are also cached under
`data/stems/uploads/` so a later session can reuse them.
After separation, select a stem and click **Find similar**. The default
**Features** search uses available rhythm and timbre descriptors. For pitched
stems, it can also compare ordered intervals between notes when both clips
have a detectable pitch sequence. That lets the same phrase match across keys.
Both search methods score every indexed 15-second window of the selected stem.
The index takes windows from audio on disk with a 5-second stride and includes
the final complete window. A source shorter than 15 seconds contributes one
window padded with silence. A full recording and a PREVIEWS clip with matching
title and artist share one result. The highest-scoring window determines
which recording and timestamp the app plays. A playback allowance below 15
seconds in `dp3/config.py` hides playback for that result.

The app starts or resumes the Features window index in the background when a
clip's stems are ready. You can also run
`python3 -m dp3.library.window_index --seconds 15` to build or refresh it offline.
After changing the feature extractors, update the window index so query and
candidate features use the same procedure. The index reuses the saved stems.
For tracks in `data/audio/other/full_songs`, first run
`python3 build.py --dataset other --stage separate`. The build stores those
stems as mono FLAC at the analysis sample rate.

### Explore the UMAP neighborhood

UMAP turns each usable 15-second stem window's rhythm and timbre descriptors
into a point on a 2D map. There is a separate map for vocals, drums, bass, and
other. The gray dots come from the saved map's snapshot of the Features window
index. A long recording can contribute several points, so its verse and chorus
can land in different neighborhoods. Silent windows lack usable coordinates.

Run a 15-second **Features** search to place the uploaded stem on its saved map.
The app centers the view on the upload and marks the three highest-ranked
matches. Hover over a gray dot to see its song, artist, stem, and excerpt start
time. Click it to play the stem excerpt when playback is available. With a dot
focused, use the arrow keys to browse and Enter to play.

Nearby dots tend to have similar rhythm and timbre. The map can be rotated or
flipped without changing those neighborhoods. The axes and directions are
layout coordinates. The numbered pins follow the search scores. Compressing
the features into two dimensions can change which dots appear closest. Search
can also use melody and refine a match with a shifted window. Several nearby
gray dots can belong to the same song, while the top three represent distinct
songs.

### Build and refresh the UMAPs

After the 15-second Features window index is complete, run
`python3 -m dp3.query.stem_umap` to fit the four maps offline and save them under
`data/index/`. Add `--stem drums` to rebuild just the drum map. Rebuild the
maps after updating the window index to refresh the gray dots. The app can
project newly indexed matches and alignment-shifted excerpts onto an existing
map in the meantime. MuQ and Features searches without a usable UMAP display
**No visualization available** alongside any ranked matches.

## Search with MuQ

Install the optional model dependencies with
`python -m pip install -r requirements-muq.txt`. After separation, select a stem,
choose **MuQ model** under **Search using**, and click **Find similar**.
**Features** is the default and uses the full feature library.

The first run downloads the
[MuQ checkpoint](https://huggingface.co/OpenMuQ/MuQ-large-msd-iter)
(about 1.33 GB, CC BY-NC 4.0). Inference runs locally. Each stem window
is resampled to mono 24 kHz. The app averages MuQ's final hidden states
over time and compares normalized vectors by cosine similarity.

Selecting MuQ starts or resumes 15-second indexing in
the background. Click **Find similar** again to include newly indexed stems.
Run `python -m dp3.query.muq_search` to prepare the 15-second index offline. The
database in `data/index/muq_15.sqlite3` reuses completed stems and refreshes
changed files. MuQ has yet to be evaluated against the feature search.

## Run the listening test

Choose **Open listening test** in the app sidebar to open a separate view.
Preparation uses the indexed 15-second PREVIEWS windows and caches Chroma and
MFCC features so it can resume. The three algorithms are compared with a
shared random reference across five sessions. Every player uses the central
10 seconds of the selected window. Duplicate comparisons share a response.

Responses and confidence ratings are saved after each trial in
`data/listening/previews_study.sqlite3`. Return to the listening-test view
to resume. After all five sessions, download the analysis CSV from that view.
See [Pilot listening test](#52-pilot-listening-test) for the completed study.

---

## ABSTRACT

This project builds a tool for finding songs with similar instrumental or vocal parts. It uses Demucs to separate uploaded audio into stems (vocals, drums, bass, and other), and the user selects one stem to find songs containing a similar stem. Indexed
stems are searched using rhythm, timbre, and ordered pitch intervals when melody is detectable. Optional MuQ search compares learned stem embeddings. The application uses 15-second queries, a persistent library for saved uploads, and a query-centered map with playable results.
In a completed one-listener pilot on PREVIEWS, the three search systems won 22/30, 24/30, and 25/30 comparisons against random on the same non-drum anchors,
respectively for Chroma + MFCC, timbre + rhythm, and timbre + rhythm + melody.
Stem-specific weighting and structure-based search remain future work.

---

## 1. INTRODUCTION

Music collections are usually browsed by metadata or whole-track similarity, which treats a song as a single mixed sound. A user, however, often remembers or wants a particular element: a drum pattern, a bass line, a vocal style. Separating a song into its components lets a user ask for songs that share a type of component, such as a similar beat or a similar bass sound, not just a similar overall sound. This project tests how well automatic source separation supports that kind of search.

Users upload a 15-second clip and separate it into stems. They can play the isolated stems or search for a similar part, such as a drum pattern or bass line. Search by musical section, such as an intro or chorus, remains future work.

The project originally centered on structure-based browsing and has since shifted toward component-level search. The shift reflects a personal use case (hearing a song, loving one component, and wanting other songs with a similar-sounding one) and a perceived gap in component-similarity software (to the author's knowledge).

The primary goal is to build and evaluate a system that separates songs into their components using a pretrained source separation model (Demucs), lets the user listen to the components, and supports similarity search at the component level. This report covers related work (Section 2), the method (Section 3), the data (Section 4), the status of each objective and preliminary results (Section 5), and lessons learned and the revised plan (Section 6).

---

## 2. RELATED WORK

Demucs separates music into stems by combining spectrogram and waveform processing [1], and its later versions add transformer layers [2]. DP3 uses the pretrained four-stem model for component-level retrieval.

Browsing collections by audio similarity on a 2D map was introduced by Pampalk et al. [3] and extended by Pampalk and Goto [4]. Khulusi et al. [5] survey music visualization. DP3 uses UMAP [6] to project the Features search catalog into four stem-specific maps and display the neighborhood around an upload. A collection-wide full-mix map and pretrained embeddings such as MERT [7] remain possible extensions.

Music similarity is subjective. Berenzweig et al. [8] compare acoustic similarity measures with human judgments, and Flexer [9] shows that disagreement between raters limits how well any similarity measure can be evaluated. This motivates defining similarity per perceptual facets such as rhythm, timbre, and melody. The completed evaluation is a single-listener pilot.

For the future-work extension to structure, music structure analysis is surveyed by Paulus et al. [10] and Nieto et al. [11]. Foote [12] introduced novelty-based segmentation from the self-similarity matrix. Later methods use spectral clustering [13], time-series structure features [14], and convolutional networks for boundaries [15], and Wang et al. [16] predict structural functions such as chorus and verse. Annotated data comes from the Harmonix Set [17], and boundary evaluation would use mir\_eval [18].

Audio analysis uses librosa [19]. Section 4 lists the indexed collections.

---

## 3. METHOD

The pipeline separates audio into stems, extracts descriptors over 15-second
windows, and indexes the descriptors for retrieval. The results panel shows
the ranked matches and their playable excerpts alongside the search visualization.

### 3.1 Separation

Each track is converted to the model's format (44.1 kHz stereo), standardized, separated with the pretrained four-stem Demucs model, and de-standardized. Stems are scaled down only if they would clip. To check faithfulness we compute the relative reconstruction residual

$$
r = \frac{\left\lVert \sum_{s} \hat{x}_s - x \right\rVert}{\lVert x \rVert}, \tag{1}
$$

where $\hat{x}_s$ are the stems and $x$ is the mix ($r = 0$ for a perfect reconstruction). Stems are stored on disk as 16-bit FLAC files. Writes are atomic, so an interrupted run never leaves a half-written entry. The listening pilot covered all four stem types produced by this model.

### 3.2 Shared Audio Analysis

Feature extraction uses mono audio at a reduced sample rate. Beat tracking
runs on the mix for each analysis clip or window. The mix provides the beat
grid and tempo for the current rhythm descriptor. The window beat tracker
checks fast grids for recurring accents that support a slower pulse. If it
cannot establish a beat grid, the rhythm descriptor uses onset periodicity
when available. A stem below the configured relative level threshold gets
zero-valued search descriptors for that window.

$$
L = 20 \log_{10} \frac{\mathrm{RMS}(\text{stem})}{\mathrm{RMS}(\text{mix})}, \tag{2}
$$

### 3.3 Historical Chroma and MFCC Search

Chroma + MFCC was the original retrieval method and is retained as a
baseline in the [pilot listening test](#52-pilot-listening-test). The
application's default live search uses the facet-based method in Section 3.4.

The historical method describes pitch-class content with 12 chroma bins and
spectral shape with 19 mel-frequency cepstral coefficients (MFCCs), omitting
the zeroth coefficient. Between successive beats, it takes the median chroma
and the mean MFCCs. A beat-level feature matrix $F \in \mathbb{R}^{d \times n}$ is collapsed into one fixed-size vector, independent of the stem's length, by concatenating the mean and standard deviation of each feature across beats:

$$
\mathbf{e} = \left[ \mu(F) ; \sigma(F) \right] \in \mathbb{R}^{2d}. \tag{3}
$$

This gives 24 values for chroma and 38 for MFCCs. For each anchor in the
pilot, both blocks are standardized per dimension across the eligible
same-stem candidate windows. Each block is scaled by the inverse square root
of its dimension before concatenation.

$$
\mathbf{e}_{\text{legacy}} =
\left[
\frac{\mathbf{z}_{\text{chroma}}}{\sqrt{24}}
\quad ; \quad
\frac{\mathbf{z}_{\text{MFCC}}}{\sqrt{38}}
\right]. \tag{4}
$$

The method ranks the 15-second candidate windows by cosine similarity to
the anchor's combined vector.

### 3.4 Current Facet-Based Search

- **Timbre** summarizes active frames using MFCCs and their deltas, spectral
  shape, and flux.
- **Rhythm** combines periodicity, beat-relative groove, and mix context.
- **Melody** compares patterns of successive semitone intervals from a
  detectable pitch line. This supports matching a phrase across keys.
  Drums use rhythm and timbre.

The search averages the available standardized cosine scores for rhythm and
timbre.
If both clips have usable pitch patterns, it adds
`(1 − baseline score) × melody overlap / 3` to that average. Missing pitch
leaves the baseline score in effect. Stem-specific weights are proposed for
a future comparison.

Window search ranks distinct songs by their best same-stem match. Features
search checks up to 12 shortlisted recordings for shared audio or a better
alignment of rhythmic onsets near the indexed window. It then keeps the
highest-scoring excerpt for each song, including any improved 15-second
alignment.

### 3.5 Pipeline Infrastructure

`build.py` runs the offline library pipeline in `dp3/library/build_pipeline.py`.
The separation stage saves stems, and the windows stage passes those stems to
`dp3/library/window_index.py` to slice windows, extract descriptors, and write
the resumable 15-second index. Both stages use the audio code in `dp3/audio/`.
The library catalog also persists user-added songs and saved clips across restarts.

Features and MuQ search live in `dp3/query/`. Features compares descriptors
for the selected stem and can project the matches onto the UMAP view. MuQ
search uses a separate index of embeddings.

### 3.6 Evaluation

The [pilot listening test](#52-pilot-listening-test) evaluates top-ranked
same-stem retrieval against random selection. It uses human judgments on
PREVIEWS, since the indexed collections supply audio without similarity
labels. Reconstruction residual and the number of stems flagged as silent
are available as separation diagnostics. The pilot evaluates retrieval
rather than source-separation quality.

---

## 4. DATA

### 4.1 Datasets

The search library supports public research collections, chart previews,
locally stored full songs, and saved uploads. Search coverage depends on the
stems and window indexes built locally. The listening pilot used only PREVIEWS.

| Collection | Current role |
|---|---|
| FMA (`fma_small`) [20] | Indexed music clips with genre labels |
| PREVIEWS (iTunes Store previews) | Source previews indexed as 15-second windows and used for the listening pilot |
| Harmonix [17] | Aligned audio is indexed for retrieval. Its beat and section annotations are available for future structure evaluation. |
| Local full songs (`data/audio/other/full_songs`) | Source recordings available for separation and 15-second indexing |
| User-added library | Locally saved clips and their extracted stems and descriptors |
| MTG-Jamendo and Music4All | Candidate collections for future evaluation |

**Table 1.** Collections and their roles.

---

## 5. STATUS OF PERFORMANCE INDICATORS

### 5.1 Status

Table 2 lists every performance indicator (PI) and its current status. Basic indicators are required, expected indicators are the target, and advanced indicators are stretch goals attempted only if time remains.

| Objective | PI | Level | Description | Status |
|---|---|---|---|---|
| 1. Separation and component analysis | PI1 | Basic | Separate songs into four stems with Demucs and cache them on disk | Done |
| | PI2 | Basic | Beat-synchronous chroma and MFCC per stem, pooled into one embedding per stem | Done |
| | PI3 | Expected | Extract rhythm and melody descriptors, index the collections, and check separation quality | Descriptors and window indexing implemented. Formal separation evaluation is pending. |
| | PI4 | Advanced | Compare pooled facet descriptors with MERT or musicnn | Optional MuQ search is available for sources with indexed embeddings. Comparative evaluation is pending. |
| 2. Similarity search | PI1 | Basic | Collection-wide full-mix baseline and UMAP view | Stem-specific UMAPs are implemented. Full-mix retrieval and visualization are future work. |
| | PI2 | Basic | Per-stem index and nearest-stem search for 15-second queries | Implemented |
| | PI3 | Expected | Component-level evaluation and stem-specific facet weighting | Pilot against random completed. Stem-specific weights remain to be tested. |
| | PI4 | Advanced | Multi-rater, per-facet listening study with rater agreement | Not started |
| 3. Interface | PI1 | Basic | Streamlit upload, separation, and waveforms | Implemented for 15-second uploads |
| | PI2 | Basic | Playback of each stem and the mix | Implemented |
| | PI3 | Expected | Component selection, query-centered stem UMAPs, and playable match previews | Implemented |
| | PI4 | Advanced | User-selectable facet weighting in the search | Not started |

**Table 2.** Status of performance indicators.

### 5.2 Pilot Listening Test

The pilot measured how often one listener preferred an algorithm’s
top-ranked stem to a random stem. It used a blinded, fixed-anchor triadic
comparison adapted from Hashizume et al. [21] and Hashizume and Toda [22].
Each trial presented a reference (X) and two candidates (A and B).
The listener chose the candidate that sounded more similar overall and
rated confidence as guessing, somewhat sure, or very sure.

**Procedure.** All clips came from PREVIEWS. The test used 40 anchors from
distinct songs, 10 each for vocals, bass, drums, and other. Each algorithm
ranked eligible same-stem 15-second windows. The random comparison drew an
eligible song uniformly and then chose one of its windows uniformly. It was
shared for each anchor across conditions. The anchor song and duplicates
identified by title and artist were excluded. Playback used the middle 10
seconds of every window.

**Conditions.** The [historical Chroma + MFCC baseline](#33-historical-chroma-and-mfcc-search),
timbre + rhythm, and timbre + rhythm + melody were each compared with
random. The two facet-based conditions share drum results because their
drum scores are identical.
The 110 planned comparisons yielded 82 distinct judgments across five
randomized sessions (18, 16, 16, 16, and 16 trials). Conditions that returned
the same excerpt for an anchor shared a judgment. No anchor appeared twice
within a session. A/B placement was randomized for each trial.

**Results.** A win means the listener chose the algorithm’s result. All
confidence levels were included in the win rate. The common-anchor totals
cover the same 30 vocal, bass, and other anchors. Overall totals also
include the shared drum comparisons.

| Stem or comparison | Chroma + MFCC | Timbre + rhythm | Timbre + rhythm + melody |
|---|---:|---:|---:|
| Vocals | 9/10 | 8/10 | 8/10 |
| Bass | 8/10 | 8/10 | 9/10 |
| Drums | 7/10 | 9/10 | Shared with timbre + rhythm |
| Other | 5/10 | 8/10 | 8/10 |
| All 40 anchors | 29/40 (72.5%) | 33/40 (82.5%) | 34/40 (85.0%) |
| Common 30 non-drum anchors | 22/30 (73.3%) | 24/30 (80.0%) | 25/30 (83.3%) |
| 95% bootstrap interval, non-drum anchors | 56.7–86.7% | 63.3–93.3% | 70.0–96.7% |

The intervals resample anchors within stem type and keep conditions paired.
Across the 82 distinct judgments, the algorithm won 8/15 guessing responses,
22/32 somewhat-sure responses, and 34/35 very-sure responses.

### 5.3 Discussion

Chroma + MFCC pools beat-level pitch-class and spectral features into a
single vector. This captures which pitches tend to occur and the general
sound of the stem. Pooling across beats discards note order and rhythmic
patterns. The current search scores timbre and rhythm separately and
uses ordered pitch intervals to detect shared melodic patterns when both
clips contain usable pitch.

All three conditions exceeded the 50% benchmark on the same 30 non-drum
anchors. Timbre + rhythm gained two wins over Chroma + MFCC on those anchors
(24/30 versus 22/30). The largest per-stem gain was for Other (8/10 versus
5/10), while Chroma + MFCC led on vocals (9/10 versus 8/10). These are
comparisons against the shared random clip. The trial design leaves open
which top result the listener would choose in a direct comparison.

Adding melody changed the top song on four anchors and gained one win
against random, on bass. The pilot estimates apply to one listener and this
PREVIEWS sample. Each ranking used five seconds per window outside the
listening excerpt. A direct comparison on fresh anchors could test whether
stem-specific weights improve the top results.

---

## 6. LESSONS LEARNED AND NEXT STEPS

- Facet priorities vary with the stem and listening task. The pilot gives a
  baseline for a direct comparison of ranking configurations.
- Reusing separated stems makes it possible to backfill descriptors and
  rebuild index windows without repeating source separation.
- Test stem-specific weighting with fresh anchors and more listeners.
- Explore full-mix retrieval and visualization.
- Evaluate structure-based search using Harmonix beat and section annotations.

---

## 7. CONCLUSION

DP3 supports component-level search over local and indexed music with
playable results. In the one-listener pilot, all three systems surpassed
random selection on the same non-drum anchors. Timbre and rhythm improved
the observed win rate over Chroma + MFCC, while melody added one win.
Direct comparison and a larger listener sample are the next steps for
evaluating facet weights.

---

## REFERENCES

[1] A. Défossez, "Hybrid spectrogram and waveform source separation," in *Proc. ISMIR 2021 Workshop on Music Source Separation*, 2021.

[2] S. Rouard, F. Massa, and A. Défossez, "Hybrid transformers for music source separation," in *Proc. IEEE Int. Conf. on Acoustics, Speech and Signal Processing (ICASSP)*, 2023.

[3] E. Pampalk, A. Rauber, and D. Merkl, "Content-based organization and visualization of music archives," in *Proc. 10th ACM Int. Conf. on Multimedia*, pp. 570–579, 2002.

[4] E. Pampalk and M. Goto, "MusicRainbow: A new user interface to discover artists using audio-based similarity and web-based labeling," in *Proc. 7th Int. Society for Music Information Retrieval Conf. (ISMIR)*, 2006.

[5] R. Khulusi, J. Kusnick, C. Meinecke, C. Gillmann, J. Focht, and S. Jänicke, "A survey on visualizations for musical data," *Computer Graphics Forum*, vol. 39, no. 6, pp. 82–110, 2020.

[6] L. McInnes, J. Healy, and J. Melville, "UMAP: Uniform manifold approximation and projection for dimension reduction," *arXiv:1802.03426*, 2018.

[7] Y. Li *et al.*, "MERT: Acoustic music understanding model with large-scale self-supervised training," in *Proc. Int. Conf. on Learning Representations (ICLR)*, 2024.

[8] A. Berenzweig, B. Logan, D. P. W. Ellis, and B. Whitman, "A large-scale evaluation of acoustic and subjective music-similarity measures," *Computer Music Journal*, vol. 28, no. 2, pp. 63–76, 2004.

[9] A. Flexer, "On inter-rater agreement in audio music similarity," in *Proc. 15th Int. Society for Music Information Retrieval Conf. (ISMIR)*, 2014.

[10] J. Paulus, M. Müller, and A. Klapuri, "State of the art report: Audio-based music structure analysis," in *Proc. 11th Int. Society for Music Information Retrieval Conf. (ISMIR)*, 2010.

[11] O. Nieto, G. J. Mysore, C. Wang, J. B. L. Smith, J. Schlüter, T. Grill, and B. McFee, "Audio-based music structure analysis: Current trends, open challenges, and applications," *Trans. Int. Society for Music Information Retrieval*, vol. 3, no. 1, pp. 246–263, 2020.

[12] J. Foote, "Automatic audio segmentation using a measure of audio novelty," in *Proc. IEEE Int. Conf. on Multimedia and Expo (ICME)*, pp. 452–455, 2000.

[13] B. McFee and D. P. W. Ellis, "Analyzing song structure with spectral clustering," in *Proc. 15th Int. Society for Music Information Retrieval Conf. (ISMIR)*, 2014.

[14] J. Serrà, M. Müller, P. Grosche, and J. L. Arcos, "Unsupervised music structure annotation by time series structure features and segment similarity," *IEEE Trans. Multimedia*, vol. 16, no. 5, pp. 1229–1240, 2014.

[15] K. Ullrich, J. Schlüter, and T. Grill, "Boundary detection in music structure analysis using convolutional neural networks," in *Proc. 15th Int. Society for Music Information Retrieval Conf. (ISMIR)*, 2014.

[16] J.-C. Wang, Y.-N. Hung, and J. B. L. Smith, "To catch a chorus, verse, intro, or anything else: Analyzing a song with structural functions," in *Proc. IEEE Int. Conf. on Acoustics, Speech and Signal Processing (ICASSP)*, 2022.

[17] O. Nieto, M. C. McCallum, M. E. P. Davies, A. Robertson, A. Stark, and E. Egozcue, "The Harmonix Set: Beats, downbeats, and functional segment annotations of Western popular music," in *Proc. 20th Int. Society for Music Information Retrieval Conf. (ISMIR)*, 2019.

[18] C. Raffel *et al.*, "mir\_eval: A transparent implementation of common MIR metrics," in *Proc. 15th Int. Society for Music Information Retrieval Conf. (ISMIR)*, 2014.

[19] B. McFee *et al.*, "librosa: Audio and music signal analysis in Python," in *Proc. 14th Python in Science Conf.*, 2015.

[20] M. Defferrard, K. Benzi, P. Vandergheynst, and X. Bresson, "FMA: A dataset for music analysis," in *Proc. 18th Int. Society for Music Information Retrieval Conf. (ISMIR)*, 2017.

[21] Y. Hashizume, L. Li, and T. Toda, “Music similarity calculation of individual instrumental sounds using metric learning,” in *Proc. APSIPA ASC*, 2022, §§ IV-B.2 and IV-C.2. [Paper](https://www.apsipa.org/proceedings/2022/APSIPA%202022/TuAM1-2/1570834877.pdf)

[22] Y. Hashizume and T. Toda, “Investigation of perceptual music similarity focusing on each instrumental part,” 2025, §§ III-A–B and IV. [Paper](https://arxiv.org/html/2502.02138)
