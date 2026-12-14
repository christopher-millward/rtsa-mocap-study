import numpy as np
import pytest

from schema import Heatmap


# ----------------------------
# Tests
# ----------------------------

class TestHeatmapPoeRange:
    """Tests for the plane of elevation (POE) range of the Heatmap schema."""

    def test_defaults_to_isb_poe_range(self):
        """POE spans [-180, 180), with 0 = abduction and 90 = flexion."""
        heatmap = Heatmap()

        assert heatmap.poe_range_start == -180
        assert heatmap.poe_range_end == 180

    @pytest.mark.parametrize(
        "bin_width, poe_range_start, poe_range_end, expected_shape",
        [
            (20, -180, 180, (9, 18)),
            (30, -180, 180, (6, 12)),
            (90, -180, 180, (2, 4)),
            (20, 0, 360, (9, 18)),
            (10, -90, 90, (18, 18)),
        ],
    )
    def test_shape_uses_full_poe_range(
        self,
        bin_width: int,
        poe_range_start: int,
        poe_range_end: int,
        expected_shape: tuple[int, int],
    ):
        """The number of POE bins is measured from poe_range_start."""
        heatmap = Heatmap(
            bin_width=bin_width,
            poe_range_start=poe_range_start,
            poe_range_end=poe_range_end,
        )

        assert heatmap.shape == expected_shape

    @pytest.mark.parametrize(
        "poe_range_start, poe_range_end",
        [
            pytest.param(180, 180, id="empty-range"),
            pytest.param(180, -180, id="reversed-range"),
        ],
    )
    def test_rejects_poe_range_start_not_less_than_end(
        self,
        poe_range_start: int,
        poe_range_end: int,
    ):
        with pytest.raises(ValueError, match="must be less than poe_range_end"):
            Heatmap(
                poe_range_start=poe_range_start,
                poe_range_end=poe_range_end,
            )

    def test_rejects_bin_width_that_does_not_divide_poe_range(self):
        """The bin width must divide the POE span, not just its end."""
        # 40 divides poe_range_end (160) but not the span (160 - -180 = 340)
        with pytest.raises(ValueError, match="must evenly divide 340"):
            Heatmap(
                bin_width=40,
                elevation_range_end=160,
                poe_range_start=-180,
                poe_range_end=160,
            )

    def test_equality_compares_poe_range_start(self):
        """Heatmaps with different POE starts are not equal."""
        isb = Heatmap(poe_range_start=-180, poe_range_end=180)
        shifted = Heatmap(poe_range_start=0, poe_range_end=360)

        assert isb == Heatmap(poe_range_start=-180, poe_range_end=180)
        assert isb != shifted

    def test_equality_still_compares_arrays(self):
        """Equal POE ranges with different data are not equal."""
        first = Heatmap(poe=np.zeros((9, 18)))
        second = Heatmap(poe=np.ones((9, 18)))

        assert first != second


class TestHeatmapElevationRange:
    """Tests for the elevation range of the Heatmap schema."""

    def test_rejects_bin_width_that_does_not_divide_elevation_range(self):
        """Otherwise the top elevation bin would be silently dropped."""
        # 40 divides the POE span (360) but not the elevation range (180)
        with pytest.raises(ValueError, match="must evenly divide 180"):
            Heatmap(bin_width=40)
