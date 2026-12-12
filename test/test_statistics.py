import pytest

from modules.statistics import _bin_labels


# ----------------------------
# Tests
# ----------------------------

class TestBinLabels:
    """Tests for _bin_labels."""

    @pytest.mark.parametrize(
        "range_start, range_end, bin_width, expected",
        [
            pytest.param(
                0, 60, 20,
                ["0–20", "20–40", "40–60"],
                id="elevation-from-zero",
            ),
            pytest.param(
                -180, 180, 90,
                ["-180–-90", "-90–0", "0–90", "90–180"],
                id="isb-poe-range",
            ),
        ],
    )
    def test_returns_one_label_per_bin(
        self,
        range_start: int,
        range_end: int,
        bin_width: int,
        expected: list[str],
    ):
        assert _bin_labels(range_start, range_end, bin_width) == expected

    def test_label_count_matches_heatmap_poe_bins(self):
        """One label per POE column of a default (ISB) heatmap."""
        labels = _bin_labels(-180, 180, 20)

        assert len(labels) == 18
        assert labels[0] == "-180–-160"
        assert labels[-1] == "160–180"
