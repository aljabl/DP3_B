"""Regression checks for the Features metric and UMAP match placement."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from dp3 import config
from dp3.query import stem_umap
from dp3.query.search import SearchResult, _facet_cosines, _facet_scaling
from dp3.ui.umap_view import render_umap_neighborhood


class StemUmapTests(unittest.TestCase):
    def test_catalog_playback_uses_the_dot_window_and_track_allowance(self) -> None:
        from dp3.app import _catalog_stem_excerpt

        with TemporaryDirectory() as folder:
            root = Path(folder)
            mix = root / "track.wav"
            stem = root / "stems" / "harmonix" / "track" / "drums.flac"
            stem.parent.mkdir(parents=True)
            sf.write(mix, np.zeros(40 * 8000), 8000)
            sf.write(stem, np.zeros(40 * 8000), 8000)
            index = SimpleNamespace(data_root=root, _mix_path=lambda *_: mix)
            with (patch("dp3.app.get_similarity_index", return_value=index),
                  patch("dp3.app._cached_result_excerpt", return_value=b"audio") as decode):
                with patch.dict(config.RESULT_EXCERPT_SECONDS_BY_TRACK, {("harmonix", "track"): 10}):
                    self.assertIsNone(_catalog_stem_excerpt("drums", "harmonix", "track", 5000))
                decode.assert_not_called()
                self.assertEqual(_catalog_stem_excerpt("drums", "harmonix", "track", 5000), b"audio")
                self.assertEqual(decode.call_args.args, (stem, stem.stat().st_mtime_ns, 5.0, 15))

    def test_plot_uses_html_markers_that_streamlit_preserves(self) -> None:
        plot = stem_umap.Neighborhood(
            np.array([[0, 1], [1, 0]]), np.array([0, 0]),
            np.array([[0, 1], [1, 0], [-1, 0]]),
            {0: ("previews", "first", 12000), 1: ("previews", "second", 5000)},
        )
        path = Path("track.wav")
        tracks = [SearchResult("previews", str(i), "drums", .9, path, path) for i in range(3)]
        catalog = render_umap_neighborhood("drums", plot, tracks,
                                          lambda dataset, track: (track, 'A&B' if track == "first" else None))
        markup = catalog.html
        self.assertIn('<div class="umap-canvas" role="group"', markup)
        self.assertEqual(markup.count('<button type="button" class="umap-dot"'), 2)
        self.assertIn('data-point="0"', markup)
        self.assertEqual(catalog.windows[0], ("previews", "first", 12000))
        self.assertIn('aria-label="first · A&amp;B · Drums stem · 00:12"', markup)
        self.assertIn('aria-label="second · Unknown Artist · Drums stem · 00:05"', markup)
        self.assertIn('<span class="umap-query"></span>', markup)
        self.assertEqual(markup.count('<span class="umap-rank"'), 3)
        self.assertNotIn("<svg", markup)

    def test_umap_cosine_uses_the_search_facet_weights(self) -> None:
        rng = np.random.default_rng(42)
        features = {
            facet: rng.random((6, config.FACET_DIMENSIONS[facet]), dtype=np.float32)
            for facet in stem_umap.FACETS
        }
        scaling = {facet: _facet_scaling(values, facet) for facet, values in features.items()}
        vectors, valid = stem_umap._normalized_features(features, scaling)
        search_scores = np.mean([
            _facet_cosines(values, values[0], scaling[facet], facet)
            for facet, values in features.items()
        ], axis=0)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(vectors @ vectors[0] / 2, search_scores, atol=1e-6)

    def test_projects_aligned_and_changed_windows_without_moving_an_indexed_match(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            artifact = stem_umap.map_path(root, "drums")
            artifact.parent.mkdir()
            artifact.touch()
            index = SimpleNamespace(data_root=root, vectors={
                facet: np.array([[1, 1], [1, 2], [2, 1]], dtype=np.float32)
                for facet in stem_umap.FACETS
            })
            query = {facet: [1, 3] for facet in stem_umap.FACETS}
            aligned = {facet: np.array([3, 1]) for facet in stem_umap.FACETS}
            start = 5.0
            matches = [
                SearchResult("previews", str(i), "drums", .9, root, root, match_start_seconds=start,
                             window_row=i, aligned_features=aligned if i == 1 else None)
                for i in range(3)
            ]
            lookup = {
                stem_umap._window_key("previews", "0", start,
                                     {facet: array[0] for facet, array in index.vectors.items()}): 0,
                stem_umap._window_key("previews", "2", start,
                                     {facet: array[0] for facet, array in index.vectors.items()}): 1,
            }
            points = np.array([[5, 7], [3, 4]], dtype=np.float32)
            model = Mock(embedding_=points, **{
                "transform.return_value": np.array([[0, 0], [1, 2], [8, 9]], dtype=np.float32),
            })
            scaling = {facet: (np.zeros(2), np.ones(2)) for facet in stem_umap.FACETS}
            with patch.object(stem_umap, "_load_map", return_value=(model, scaling, lookup)):
                result = stem_umap.project_neighborhood("drums", index, query, matches)
            np.testing.assert_array_equal(result.query, [0, 0])
            np.testing.assert_array_equal(result.matches, [[5, 7], [1, 2], [8, 9]])
            self.assertEqual(result.windows[0], ("previews", "0", 5000))
            projected = model.transform.call_args.args[0]
            np.testing.assert_allclose(projected[1, :2], np.array([3, 1]) / np.sqrt(10))
            np.testing.assert_allclose(projected[2, :2], np.array([2, 1]) / np.sqrt(5))


if __name__ == "__main__":
    unittest.main()
