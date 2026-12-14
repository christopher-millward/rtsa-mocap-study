from datetime import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from modules.general_utilities import add_percent_of_total_heatmaps
from modules.statistics import (
    CI_LOWER,
    CI_UPPER,
    DOMINANT_ARM_SURGERY,
    FILENAME,
    MOCAP_DURATION,
    NON_OPERATED,
    NON_OPERATED_CUMULATIVE_ROTATION,
    NON_OPERATED_ROTATION_RATE,
    OPERATED,
    OPERATED_CUMULATIVE_ROTATION,
    OPERATED_ROTATION_RATE,
    PARTICIPANT,
    SEX_CODE,
    STATISTIC,
    _bin_labels,
    _check_enough_data,
    _compare_operated_arm_groups,
    _compare_operated_to_non_operated,
    _create_analysis_dataframe,
    _create_demographics_summary_table,
    _create_percent_of_total_tables,
    _describe_distribution,
    _save_tables_to_excel,
    _select_complete_cases,
    _time_to_hours,
    _to_finite_float,
    _validate_analysis_data,
    create_rotation_data_dataframe,
    main,
    operated_rotation_rate_subgroups,
    run_statistics,
)
from schema import ArmRotationDetails, Heatmap, ParticipantDetails, RotationData

MOCAP_HOURS = 10.0

# ----------------------------
# Helper Functions
# ----------------------------


def _create_rotation_data(
    rotation_rate: float | None,
    motion: np.ndarray | None = None,
    mocap_duration: float = MOCAP_HOURS,
) -> RotationData:
    """Create RotationData for one arm recorded for `mocap_duration` hours.

    The cumulative rotation heatmap (2 elevation x 4 POE bins) distributes
    the arm's trace total across the bins in proportion to `motion`
    (uniform by default), so its bins sum to the trace total.
    """
    if motion is None:
        motion = np.ones((2, 4), dtype=np.float64)
    trace_total = (
        None if rotation_rate is None else rotation_rate * mocap_duration)
    scale = 1.0 if trace_total is None else trace_total / motion.sum()
    heatmap = Heatmap(
        bin_width=90,
        elevation=np.ones((2, 4), dtype=np.float64),
        poe=np.ones((2, 4), dtype=np.float64),
        ir_er=np.ones((2, 4), dtype=np.float64),
        cumulative_motion=motion * scale,
        sample_count=np.ones((2, 4), dtype=np.int32),
    )
    return RotationData(
        trace_total=None if trace_total is None else np.float64(trace_total),
        rotation_rate=(
            None if rotation_rate is None else np.float64(rotation_rate)),
        cumulative_rotation_heatmap=heatmap,
    )


def _create_participant(
    filename: str,
    operated_rate: float | None,
    non_operated_rate: float | None,
    rtsa_side: str = "right",
    sex: str = "F",
    rtsa_on_dominant_arm: bool | None = True,
    operated_motion: np.ndarray | None = None,
    non_operated_motion: np.ndarray | None = None,
    age: int = 70,
    start_time: time = time(9, 0, 0),
    mocap_duration: float = MOCAP_HOURS,
) -> ParticipantDetails:
    """Create a participant whose arms have the given rotation rates."""
    operated = ArmRotationDetails(
        humerothoracic=_create_rotation_data(
            operated_rate, operated_motion, mocap_duration))
    non_operated = ArmRotationDetails(
        humerothoracic=_create_rotation_data(
            non_operated_rate, non_operated_motion, mocap_duration))
    left, right = (
        (operated, non_operated) if rtsa_side == "left"
        else (non_operated, operated)
    )
    return ParticipantDetails(
        filename=Path(filename),
        rtsa_side=rtsa_side,  # type: ignore
        tsa_side=None,
        dominant_arm="right",
        age=age,
        sex=sex,
        start_time=start_time,
        left=left,
        right=right,
        mocap_duration=np.float64(mocap_duration),
        rtsa_on_dominant_arm=rtsa_on_dominant_arm,
    )


def _create_analysis_data(rows: list[tuple]) -> pd.DataFrame:
    """Build validated-style analysis data from
    (operated rate, non-operated rate, sex, RTSA on dominant arm) rows."""
    return pd.DataFrame(
        [
            {
                PARTICIPANT: i,
                FILENAME: Path(f"participant_{i:02d}.txt"),
                OPERATED: operated,
                NON_OPERATED: non_operated,
                SEX_CODE: sex,
                DOMINANT_ARM_SURGERY: dominant,
            }
            for i, (operated, non_operated, sex, dominant) in enumerate(rows)
        ]
    )


def _table_value(table: pd.DataFrame, column: str, statistic: str):
    """Return one cell of a statistics table (one row per statistic)."""
    return table.loc[table[STATISTIC] == statistic, column].item()


# Realistic humerothoracic rotation rates (degrees per hour)
PAIRED_RATES = [
    (52000.0, 49000.0),
    (61000.0, 76000.0),
    (47000.0, 41000.0),
    (88000.0, 81000.0),
    (135000.0, 127000.0),
    (58000.0, 63000.0),
    (43000.0, 36000.0),
]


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


class TestToFiniteFloat:
    """Tests for _to_finite_float."""

    def test_returns_finite_rotation_rate_as_float(self):
        result = _to_finite_float(np.float64(61234.5))

        assert isinstance(result, float)
        assert result == 61234.5

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(None, id="not-measured"),
            pytest.param(np.float64(np.nan), id="nan"),
            pytest.param(np.float64(np.inf), id="inf"),
            pytest.param(np.float64(-np.inf), id="negative-inf"),
        ],
    )
    def test_treats_missing_or_infinite_measurements_as_missing(self, value):
        """e.g. a rate divided by a zero duration must not enter the tests."""
        assert np.isnan(_to_finite_float(value))

    def test_raises_for_non_numeric_value(self):
        """A non-number is a data error, not a missing measurement."""
        with pytest.raises(ValueError):
            _to_finite_float("not recorded")


class TestCreateRotationDataDataframe:
    """Tests for create_rotation_data_dataframe."""

    @pytest.mark.parametrize("rtsa_side", ["left", "right"])
    def test_assigns_each_arm_by_rtsa_side(self, rtsa_side):
        participant = _create_participant(
            "participant_01.txt", 60000.0, 45000.0, rtsa_side=rtsa_side)

        result = create_rotation_data_dataframe([participant])

        row = result.iloc[0]
        assert row[OPERATED_ROTATION_RATE] == 60000.0
        assert row[NON_OPERATED_ROTATION_RATE] == 45000.0
        assert row[OPERATED_CUMULATIVE_ROTATION] == 60000.0 * MOCAP_HOURS
        assert row[NON_OPERATED_CUMULATIVE_ROTATION] == 45000.0 * MOCAP_HOURS
        assert row[MOCAP_DURATION] == MOCAP_HOURS

    def test_one_row_per_participant_in_order(self):
        participants = [
            _create_participant("participant_01.txt", 60000.0, 45000.0),
            _create_participant(
                "participant_02.txt", 70000.0, 55000.0, rtsa_side="left"),
        ]

        result = create_rotation_data_dataframe(participants)

        assert result["participant"].tolist() == [0, 1]
        assert result[OPERATED_ROTATION_RATE].tolist() == [60000.0, 70000.0]


class TestCreateAnalysisDataframe:
    """Tests for _create_analysis_dataframe."""

    @pytest.mark.parametrize("rtsa_side", ["left", "right"])
    def test_assigns_each_arm_by_rtsa_side(self, rtsa_side):
        participant = _create_participant(
            "participant_01.txt", 60000.0, 45000.0, rtsa_side=rtsa_side)

        result = _create_analysis_dataframe([participant])

        assert result.at[0, OPERATED] == 60000.0
        assert result.at[0, NON_OPERATED] == 45000.0

    def test_stores_unmeasured_rotation_rate_as_missing(self):
        participant = _create_participant(
            "participant_01.txt", 60000.0, None)

        result = _create_analysis_dataframe([participant])

        assert result.at[0, OPERATED] == 60000.0
        assert np.isnan(result.at[0, NON_OPERATED])


class TestValidateAnalysisData:
    """Tests for _validate_analysis_data."""

    @pytest.mark.parametrize(
        "sex",
        [
            pytest.param("m", id="lowercase"),
            pytest.param("Male", id="spelled-out"),
            pytest.param("U", id="unknown-code"),
            pytest.param(None, id="not-recorded"),
        ],
    )
    def test_sets_invalid_sex_to_missing_with_warning(self, sex):
        analysis_data = _create_analysis_data([
            (60000.0, 45000.0, "M", True),
            (70000.0, 55000.0, sex, True),
            (80000.0, 65000.0, "F", False),
        ])

        with pytest.warns(UserWarning, match="'sex' has unexpected values"):
            result = _validate_analysis_data(analysis_data)

        assert result[SEX_CODE].iloc[0] == "M"
        assert pd.isna(result[SEX_CODE].iloc[1])
        assert result[SEX_CODE].iloc[2] == "F"

    @pytest.mark.parametrize(
        "dominant",
        [
            pytest.param("yes", id="text"),
            pytest.param(1, id="integer"),
            pytest.param(None, id="not-recorded"),
        ],
    )
    def test_sets_invalid_dominant_arm_surgery_to_missing_with_warning(
        self,
        dominant,
    ):
        """Values are never recoded, e.g. 1 is not assumed to mean True."""
        analysis_data = _create_analysis_data([
            (60000.0, 45000.0, "M", True),
            (70000.0, 55000.0, "F", dominant),
            (80000.0, 65000.0, "F", np.False_),
        ])

        with pytest.warns(
            UserWarning, match="'rtsa_on_dominant_arm' has unexpected values"
        ):
            result = _validate_analysis_data(analysis_data)

        assert result[DOMINANT_ARM_SURGERY].iloc[0] == True  # noqa: E712
        assert pd.isna(result[DOMINANT_ARM_SURGERY].iloc[1])
        assert result[DOMINANT_ARM_SURGERY].iloc[2] == False  # noqa: E712

    def test_keeps_rotation_rates_of_participants_with_invalid_values(self):
        """An invalid sex must only remove the participant from sex groups."""
        analysis_data = _create_analysis_data([
            (60000.0, 45000.0, "M", True),
            (70000.0, 55000.0, "U", True),
        ])

        with pytest.warns(UserWarning):
            result = _validate_analysis_data(analysis_data)

        assert len(result) == 2
        assert result[OPERATED].tolist() == [60000.0, 70000.0]
        assert result[NON_OPERATED].tolist() == [45000.0, 55000.0]

    def test_warns_when_participants_share_a_filename(self):
        """They may be the same person, which breaks independence."""
        analysis_data = _create_analysis_data([
            (60000.0, 45000.0, "M", True),
            (70000.0, 55000.0, "F", True),
        ])
        analysis_data[FILENAME] = Path("participant_01.txt")

        with pytest.warns(UserWarning, match="share a filename"):
            _validate_analysis_data(analysis_data)


class TestSelectCompleteCases:
    """Tests for _select_complete_cases."""

    def test_excludes_participants_missing_a_required_value(self):
        analysis_data = _create_analysis_data([
            (60000.0, 45000.0, "M", True),
            (70000.0, np.nan, "F", True),
            (80000.0, 65000.0, "F", False),
        ])

        with pytest.warns(
            UserWarning,
            match="Pairs: participant 1 excluded \\(missing non-operated\\)",
        ):
            result = _select_complete_cases(
                analysis_data, [OPERATED, NON_OPERATED], "Pairs")

        assert result[PARTICIPANT].tolist() == [0, 2]

    def test_keeps_participants_missing_only_an_unused_value(self):
        """A missing sex must not remove a participant from the arm pairs."""
        analysis_data = _create_analysis_data([
            (60000.0, 45000.0, "M", True),
            (70000.0, 55000.0, np.nan, np.nan),
        ])

        result = _select_complete_cases(
            analysis_data, [OPERATED, NON_OPERATED], "Pairs")

        assert result[PARTICIPANT].tolist() == [0, 1]


class TestCheckEnoughData:
    """Tests for _check_enough_data."""

    def test_accepts_groups_of_at_least_three(self):
        _check_enough_data({"Male": 3, "Female": 11}, "Sex")

    def test_raises_when_any_group_has_fewer_than_three(self):
        with pytest.raises(ValueError, match="fewer than 3 participants"):
            _check_enough_data(
                {"Dominant arm": 15, "Non-dominant arm": 2}, "Dominance")


class TestDescribeDistribution:
    """Tests for _describe_distribution."""

    def test_matches_hand_calculated_statistics(self):
        values = pd.Series([40000.0, 50000.0, 60000.0, 70000.0, 80000.0])
        sample_sd = np.sqrt(
            sum((v - 60000.0) ** 2 for v in values) / (len(values) - 1))
        margin = stats.t.ppf(0.975, df=4) * sample_sd / np.sqrt(5)

        result = _describe_distribution(values)

        assert result["n"] == 5
        assert result["Mean"] == pytest.approx(60000.0)
        assert result["Std"] == pytest.approx(sample_sd)
        assert result[f"Mean {CI_LOWER}"] == pytest.approx(60000.0 - margin)
        assert result[f"Mean {CI_UPPER}"] == pytest.approx(60000.0 + margin)
        assert result["CoV"] == pytest.approx(sample_sd / 60000.0)
        assert result["Median"] == pytest.approx(60000.0)
        assert result["Q1 (25th percentile)"] == pytest.approx(50000.0)
        assert result["Q3 (75th percentile)"] == pytest.approx(70000.0)
        assert result["Min"] == 40000.0
        assert result["Max"] == 80000.0
        assert result["Skewness"] == pytest.approx(0.0)
        assert 0.0 <= result["Shapiro-Wilk p"] <= 1.0

    def test_skewness_is_positive_for_right_skewed_rates(self):
        """One very active participant gives a long right tail."""
        values = pd.Series([45000.0, 48000.0, 52000.0, 55000.0, 135000.0])

        result = _describe_distribution(values)

        assert result["Skewness"] > 0
        assert result["Median"] < result["Mean"]

    @pytest.mark.parametrize(
        "values, has_ci",
        [
            pytest.param([52000.0], False, id="one-participant"),
            pytest.param([52000.0, 65000.0], True, id="two-participants"),
        ],
    )
    def test_undefined_statistics_are_nan_for_tiny_groups(
        self,
        values,
        has_ci,
    ):
        result = _describe_distribution(pd.Series(values))

        assert np.isfinite(result[f"Mean {CI_LOWER}"]) == has_ci
        assert np.isfinite(result[f"Mean {CI_UPPER}"]) == has_ci
        assert np.isnan(result["Skewness"])
        assert np.isnan(result["Shapiro-Wilk p"])


class TestTimeToHours:
    """Tests for _time_to_hours."""

    @pytest.mark.parametrize(
        "clock_time, expected",
        [
            pytest.param(time(0, 0, 0), 0.0, id="midnight"),
            pytest.param(time(13, 30, 0), 13.5, id="half-hour"),
            pytest.param(time(9, 15, 36), 9.26, id="seconds"),
        ],
    )
    def test_converts_clock_time_to_hours_after_midnight(
        self,
        clock_time,
        expected,
    ):
        assert _time_to_hours(clock_time) == pytest.approx(expected)  # type: ignore

    @pytest.mark.parametrize(
        "clock_time",
        [
            pytest.param(None, id="none"),
            pytest.param(np.nan, id="nan"),
            pytest.param(pd.NaT, id="nat"),
        ],
    )
    def test_missing_start_time_is_missing_not_midnight(self, clock_time):
        assert np.isnan(_time_to_hours(clock_time))


class TestCreateDemographicsSummaryTable:
    """Tests for _create_demographics_summary_table."""

    @staticmethod
    def create_demographics_data(rows: list[tuple]) -> pd.DataFrame:
        """Build demographics data from
        (age, sex, start time, RTSA on dominant arm) rows."""
        return pd.DataFrame(
            [
                {
                    "participant": i,
                    "filename": Path(f"participant_{i:02d}.txt"),
                    "Age": age,
                    "Sex": sex,
                    "Handedness": "right",
                    "RTSA side": "right",
                    "RTSA On Dominant Arm": dominant,
                    "Start Time": start_time,
                    MOCAP_DURATION: MOCAP_HOURS + 0.5 * i,
                }
                for i, (age, sex, start_time, dominant) in enumerate(rows)
            ]
        )

    @staticmethod
    def summary_cell(
        table: pd.DataFrame,
        characteristic: str,
        statistic: str,
        column: str,
    ) -> str:
        """Return one cell, given the (blanked) characteristic block."""
        blocks = table["Characteristic"].replace("", np.nan).ffill()
        rows = (blocks == characteristic) & (table["Statistic"] == statistic)
        return table.loc[rows, column].item()

    @pytest.fixture
    def summary(self) -> pd.DataFrame:
        demographics_data = self.create_demographics_data([
            (65, "F", time(9, 0, 0), True),
            (70, "F", time(10, 0, 0), False),
            (75, "F", time(11, 0, 0), None),
            (60, "M", None, True),
            (80, "M", None, True),
            (72, "U", time(10, 0, 0), True),
        ])
        return _create_demographics_summary_table(demographics_data)

    def test_groups_by_sex_and_includes_everyone_in_all(self, summary):
        assert list(summary.columns) == [
            "Characteristic",
            "Statistic",
            "Female (n = 3)",
            "Male (n = 2)",
            "All (n = 6)",
        ]

    def test_reports_age_mean_and_sample_sd_per_group(self, summary):
        assert self.summary_cell(
            summary, "Age (years)", "Mean ± SD", "Female (n = 3)"
        ) == "70.0 ± 5.0"
        assert self.summary_cell(
            summary, "Age (years)", "Mean ± SD", "Male (n = 2)"
        ) == "70.0 ± 14.1"

    def test_reports_start_time_as_clock_time_with_sd_in_minutes(
        self,
        summary,
    ):
        characteristic = "Recording start time (hh:mm)"

        assert self.summary_cell(
            summary, characteristic, "Mean ± SD", "Female (n = 3)"
        ) == "10:00 ± 60 min"
        assert self.summary_cell(
            summary, characteristic, "Median [IQR]", "Female (n = 3)"
        ) == "10:00 [09:30–10:30]"

    def test_group_with_no_recorded_start_times_reports_zero_n(self, summary):
        """Missing start times are left out, not treated as midnight."""
        characteristic = "Recording start time (hh:mm)"

        assert self.summary_cell(
            summary, characteristic, "n", "Male (n = 2)") == "0"
        assert self.summary_cell(
            summary, characteristic, "Mean ± SD", "Male (n = 2)") == "-"
        assert self.summary_cell(
            summary, characteristic, "n", "All (n = 6)") == "4"

    def test_count_percentage_excludes_missing_values(self, summary):
        """1 of 2 recorded is 50%, not 1 of 3 participants (33%)."""
        assert self.summary_cell(
            summary, "RTSA on dominant arm, n (%)", "Yes", "Female (n = 3)"
        ) == "1 (50%)"
        assert self.summary_cell(
            summary, "RTSA on dominant arm, n (%)", "Yes", "All (n = 6)"
        ) == "4 (80%)"

    def test_single_participant_group_has_no_sd_or_skewness(self):
        demographics_data = self.create_demographics_data([
            (65, "F", time(9, 0, 0), True),
            (70, "F", time(10, 0, 0), False),
            (75, "F", time(11, 0, 0), True),
            (60, "M", time(8, 0, 0), True),
        ])

        summary = _create_demographics_summary_table(demographics_data)

        assert self.summary_cell(
            summary, "Age (years)", "Mean ± SD", "Male (n = 1)"
        ) == "60.0 ± -"
        assert self.summary_cell(
            summary, "Recording start time (hh:mm)", "Mean ± SD",
            "Male (n = 1)",
        ) == "08:00 ± -"
        assert self.summary_cell(
            summary, "Age (years)", "Skewness", "Male (n = 1)") == "–"


class TestCompareOperatedToNonOperated:
    """Tests for _compare_operated_to_non_operated."""

    @pytest.fixture
    def analysis_data(self) -> pd.DataFrame:
        return _create_analysis_data([
            (operated, non_operated, "F", True)
            for operated, non_operated in PAIRED_RATES
        ])

    def test_uses_paired_t_test_on_participant_differences(
        self,
        analysis_data,
    ):
        operated = analysis_data[OPERATED]
        non_operated = analysis_data[NON_OPERATED]
        expected = stats.ttest_rel(operated, non_operated)
        independent = stats.ttest_ind(operated, non_operated)
        expected_ci = expected.confidence_interval(confidence_level=0.95)

        _, difference_table = _compare_operated_to_non_operated(
            analysis_data)

        column = "Operated - Non-operated"
        p_value = _table_value(difference_table, column, "p-value")
        assert p_value == pytest.approx(expected.pvalue)
        assert p_value != pytest.approx(independent.pvalue)
        assert _table_value(
            difference_table, column, "t-statistic"
        ) == pytest.approx(expected.statistic)
        assert _table_value(
            difference_table, column, "Degrees of freedom"
        ) == len(PAIRED_RATES) - 1
        assert _table_value(
            difference_table, column, CI_LOWER
        ) == pytest.approx(expected_ci.low)
        assert _table_value(
            difference_table, column, CI_UPPER
        ) == pytest.approx(expected_ci.high)

    def test_difference_is_operated_minus_non_operated(self, analysis_data):
        differences = analysis_data[OPERATED] - analysis_data[NON_OPERATED]

        _, difference_table = _compare_operated_to_non_operated(
            analysis_data)

        column = "Operated - Non-operated"
        assert _table_value(
            difference_table, column, "Mean"
        ) == pytest.approx(differences.mean())
        assert _table_value(
            difference_table, column, "Std"
        ) == pytest.approx(differences.std())
        assert _table_value(
            difference_table, column, "Wilcoxon signed-rank p"
        ) == pytest.approx(stats.wilcoxon(differences).pvalue)

    def test_excludes_participants_missing_either_arm(self, analysis_data):
        """Both tables use the same complete pairs."""
        analysis_data.loc[0, NON_OPERATED] = np.nan
        complete = analysis_data.iloc[1:]

        with pytest.warns(UserWarning, match="participant 0 excluded"):
            distribution_table, difference_table = (
                _compare_operated_to_non_operated(analysis_data)
            )

        assert _table_value(
            difference_table, "Operated - Non-operated", "n"
        ) == len(PAIRED_RATES) - 1
        assert _table_value(
            distribution_table, "Operated", "n") == len(PAIRED_RATES) - 1
        assert _table_value(
            distribution_table, "Operated", "Mean"
        ) == pytest.approx(complete[OPERATED].mean())

    def test_raises_when_fewer_than_three_pairs(self):
        analysis_data = _create_analysis_data([
            (60000.0, 45000.0, "M", True),
            (70000.0, 55000.0, "F", True),
        ])

        with pytest.raises(ValueError, match="too few to test"):
            _compare_operated_to_non_operated(analysis_data)


class TestCompareOperatedArmGroups:
    """Tests for _compare_operated_arm_groups."""

    # Men: few, tightly clustered. Women: more, widely spread.
    MALE_RATES = [55000.0, 57000.0, 59000.0]
    FEMALE_RATES = [40000.0, 52000.0, 70000.0, 95000.0, 135000.0]

    @pytest.fixture
    def analysis_data(self) -> pd.DataFrame:
        return _create_analysis_data(
            [(rate, 50000.0, "M", True) for rate in self.MALE_RATES]
            + [(rate, 50000.0, "F", False) for rate in self.FEMALE_RATES]
        )

    def compare_sex(self, analysis_data):
        return _compare_operated_arm_groups(
            analysis_data,
            column=SEX_CODE,
            levels={"Male": "M", "Female": "F"},
            comparison_name="Male vs female operated arms",
        )

    def test_uses_welch_t_test(self, analysis_data):
        """Group sizes and variances differ, so Welch and Student differ."""
        welch = stats.ttest_ind(
            self.MALE_RATES, self.FEMALE_RATES, equal_var=False)
        student = stats.ttest_ind(
            self.MALE_RATES, self.FEMALE_RATES, equal_var=True)
        welch_ci = welch.confidence_interval(confidence_level=0.95)

        _, difference_table = self.compare_sex(analysis_data)

        column = "Male - Female"
        p_value = _table_value(difference_table, column, "p-value")
        assert p_value == pytest.approx(welch.pvalue)
        assert p_value != pytest.approx(student.pvalue)
        assert _table_value(
            difference_table, column, "Degrees of freedom"
        ) == pytest.approx(welch.df)  # type: ignore
        assert _table_value(
            difference_table, column, CI_LOWER
        ) == pytest.approx(welch_ci.low)
        assert _table_value(
            difference_table, column, CI_UPPER
        ) == pytest.approx(welch_ci.high)
        assert _table_value(
            difference_table, column, "Mann-Whitney U p"
        ) == pytest.approx(
            stats.mannwhitneyu(self.MALE_RATES, self.FEMALE_RATES).pvalue)

    def test_difference_is_first_group_minus_second(self, analysis_data):
        _, difference_table = self.compare_sex(analysis_data)

        assert _table_value(
            difference_table, "Male - Female", "Mean"
        ) == pytest.approx(
            np.mean(self.MALE_RATES) - np.mean(self.FEMALE_RATES))
        assert _table_value(
            difference_table, "Male - Female", "n"
        ) == len(self.MALE_RATES) + len(self.FEMALE_RATES)

    def test_compares_operated_arm_not_non_operated_arm(self, analysis_data):
        distribution_table, _ = self.compare_sex(analysis_data)

        assert _table_value(
            distribution_table, "Male", "Mean"
        ) == pytest.approx(np.mean(self.MALE_RATES))
        assert _table_value(
            distribution_table, "Female", "Mean"
        ) == pytest.approx(np.mean(self.FEMALE_RATES))

    def test_excludes_participants_missing_the_group_value(
        self,
        analysis_data,
    ):
        analysis_data.loc[len(analysis_data)] = {
            PARTICIPANT: 99,
            FILENAME: Path("participant_99.txt"),
            OPERATED: 200000.0,
            NON_OPERATED: 50000.0,
            SEX_CODE: np.nan,
            DOMINANT_ARM_SURGERY: True,
        }

        with pytest.warns(UserWarning, match="participant 99 excluded"):
            distribution_table, _ = self.compare_sex(analysis_data)

        assert _table_value(
            distribution_table, "Male", "n") == len(self.MALE_RATES)
        assert _table_value(
            distribution_table, "Female", "n") == len(self.FEMALE_RATES)

    def test_raises_when_a_group_has_fewer_than_three(self, analysis_data):
        """3 dominant and 5 non-dominant arms: move one to leave 2 dominant."""
        analysis_data.loc[0, DOMINANT_ARM_SURGERY] = False

        with pytest.raises(ValueError, match="too few to test"):
            _compare_operated_arm_groups(
                analysis_data,
                column=DOMINANT_ARM_SURGERY,
                levels={"Dominant": True, "Non-dominant": False},
                comparison_name="Dominant vs non-dominant operated arms",
            )


class TestOperatedRotationRateSubgroups:
    """Tests for operated_rotation_rate_subgroups."""

    def test_splits_operated_arm_rates_by_sex_and_dominance(self):
        participants = [
            _create_participant("p1.txt", 60000.0, 1.0, "right", "M", True),
            _create_participant("p2.txt", 70000.0, 2.0, "left", "F", True),
            _create_participant("p3.txt", 80000.0, 3.0, "right", "F", False),
        ]

        result = operated_rotation_rate_subgroups(participants)

        assert result["Sex"]["Male"].tolist() == [60000.0]
        assert result["Sex"]["Female"].tolist() == [70000.0, 80000.0]
        assert result["Dominance"]["Dominant arm"].tolist() == [
            60000.0, 70000.0]
        assert result["Dominance"]["Non-dominant arm"].tolist() == [80000.0]

    def test_invalid_sex_only_excludes_participant_from_sex_groups(self):
        participants = [
            _create_participant("p1.txt", 60000.0, 1.0, "right", "M", True),
            _create_participant("p2.txt", 70000.0, 2.0, "left", "U", True),
        ]

        with pytest.warns(UserWarning):
            result = operated_rotation_rate_subgroups(participants)

        assert result["Sex"]["Male"].tolist() == [60000.0]
        assert result["Sex"]["Female"].tolist() == []
        assert result["Dominance"]["Dominant arm"].tolist() == [
            60000.0, 70000.0]


class TestCreatePercentOfTotalTables:
    """Tests for _create_percent_of_total_tables.

    Heatmaps have 2 elevation bins (0-90, 90-180) x 4 POE bins
    (-180--90, -90-0, 0-90, 90-180). Each motion grid sums to 100, so it is
    also that arm's percentage of total motion.
    """

    @staticmethod
    def create_data(operated_motions: list[np.ndarray]) -> list:
        uniform = np.full((2, 4), 12.5)
        participants = [
            _create_participant(
                f"participant_{i:02d}.txt",
                60000.0,
                50000.0,
                rtsa_side="left" if i % 2 else "right",
                operated_motion=motion,
                non_operated_motion=uniform,
            )
            for i, motion in enumerate(operated_motions)
        ]
        return add_percent_of_total_heatmaps(participants)

    def test_mean_table_averages_each_bin_across_participants(self):
        data = self.create_data([
            np.array([[30.0, 10.0, 0.0, 0.0], [0.0, 0.0, 0.0, 60.0]]),
            np.array([[10.0, 10.0, 0.0, 0.0], [0.0, 0.0, 0.0, 80.0]]),
        ])

        mean_table, sd_table = _create_percent_of_total_tables(
            data, "operated", "mean")

        values = mean_table.iloc[:, 1:].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(
            values, [[20.0, 10.0, 0.0, 0.0], [0.0, 0.0, 0.0, 70.0]])
        assert values.sum() == pytest.approx(100.0)
        sd_values = sd_table.iloc[:, 1:].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(
            sd_values,
            [[np.sqrt(200.0), 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, np.sqrt(200.0)]],
        )

    def test_rows_are_elevation_bins_and_columns_are_poe_bins(self):
        """A transposed grid would report motion in the wrong posture."""
        motion = np.zeros((2, 4))
        motion[1, 3] = 100.0  # elevation 90-180, POE 90-180
        data = self.create_data([motion, motion])

        mean_table, _ = _create_percent_of_total_tables(
            data, "operated", "mean")

        assert mean_table.iloc[:, 0].tolist() == ["0–90", "90–180"]
        assert list(mean_table.columns[1:]) == [
            "-180–-90", "-90–0", "0–90", "90–180"]
        assert mean_table.iloc[1]["90–180"] == pytest.approx(100.0)
        assert mean_table.iloc[0]["90–180"] == pytest.approx(0.0)

    def test_summarizes_requested_side(self):
        data = self.create_data([
            np.array([[100.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
            np.array([[100.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
        ])

        mean_table, _ = _create_percent_of_total_tables(
            data, "non_operated", "mean")

        np.testing.assert_allclose(
            mean_table.iloc[:, 1:].to_numpy(dtype=np.float64), 12.5)
        assert mean_table.columns[0].startswith("Non-operated arm (n = 2)")

    def test_median_tables_report_median_and_quartiles(self):
        motions = []
        for first_bin in (10.0, 30.0, 50.0):
            motion = np.zeros((2, 4))
            motion[0, 0] = first_bin
            motion[1, 3] = 100.0 - first_bin
            motions.append(motion)
        data = self.create_data(motions)

        median_table, q1_table, q3_table = _create_percent_of_total_tables(
            data, "operated", "median")

        assert median_table.iloc[0]["-180–-90"] == pytest.approx(30.0)
        assert q1_table.iloc[0]["-180–-90"] == pytest.approx(20.0)
        assert q3_table.iloc[0]["-180–-90"] == pytest.approx(40.0)
        assert median_table.iloc[1]["90–180"] == pytest.approx(70.0)


class TestSaveTablesToExcel:
    """Tests for _save_tables_to_excel."""

    def test_stacks_tables_on_a_sheet_without_overwriting(
        self,
        tmp_path: Path,
    ):
        distribution = pd.DataFrame(
            {"Statistic": ["n", "Mean"], "Operated": [19, 65000.0]})
        difference = pd.DataFrame(
            {"Statistic": ["n", "Mean", "p-value"],
             "Operated - Non-operated": [19, -2500.0, 0.34]})
        out_path = tmp_path / "statistics_output.xlsx"

        _save_tables_to_excel(
            {"operated_vs_non_operated": [distribution, difference]},
            out_path,
        )

        sheet = pd.read_excel(
            out_path, sheet_name="operated_vs_non_operated", header=None)
        assert sheet.iloc[0].tolist() == ["Statistic", "Operated"]
        assert sheet.iloc[2].tolist() == ["Mean", 65000.0]
        assert sheet.iloc[3].isna().all()
        assert sheet.iloc[4].tolist() == [
            "Statistic", "Operated - Non-operated"]
        assert sheet.iloc[7].tolist() == ["p-value", 0.34]

    def test_writes_one_sheet_per_entry(self, tmp_path: Path):
        table = pd.DataFrame({"Statistic": ["n"], "Value": [19]})
        out_path = tmp_path / "statistics_output.xlsx"

        _save_tables_to_excel(
            {"male_vs_female": [table], "dominant_vs_non_dominant": [table]},
            out_path,
        )

        sheets = pd.read_excel(out_path, sheet_name=None)
        assert list(sheets) == ["male_vs_female", "dominant_vs_non_dominant"]


class TestRunStatistics:
    """End-to-end tests for run_statistics."""

    # (operated rate, non-operated rate, sex, RTSA on dominant arm)
    PARTICIPANTS = [
        (52000.0, 49000.0, "M", True),
        (61000.0, 76000.0, "M", True),
        (47000.0, 41000.0, "M", False),
        (88000.0, 81000.0, "M", True),
        (135000.0, 127000.0, "F", True),
        (58000.0, 63000.0, "F", False),
        (43000.0, 36000.0, "F", False),
        (77000.0, 85000.0, "F", True),
    ]

    @staticmethod
    def read_statistic(out_path: Path, sheet: str, statistic: str) -> float:
        """Return the value of a statistic in a two-column results sheet."""
        table = pd.read_excel(out_path, sheet_name=sheet, header=None)
        return table.loc[table[0] == statistic, 1].item()

    @pytest.fixture
    def out_path(self, tmp_path: Path) -> Path:
        data = add_percent_of_total_heatmaps([
            _create_participant(
                f"participant_{i:02d}.txt",
                operated,
                non_operated,
                rtsa_side="left" if i % 2 else "right",
                sex=sex,
                rtsa_on_dominant_arm=dominant,
                age=62 + 3 * i,
                start_time=time(8 + i % 3, 15 * (i % 4), 0),
                mocap_duration=MOCAP_HOURS + 0.5 * i,
            )
            for i, (operated, non_operated, sex, dominant)
            in enumerate(self.PARTICIPANTS)
        ])
        out_path = tmp_path / "statistics_output.xlsx"
        run_statistics(data, out_path)
        return out_path

    def test_writes_every_results_sheet(self, out_path):
        sheets = pd.read_excel(out_path, sheet_name=None)

        assert list(sheets) == [
            "raw_demographics",
            "demographics_summary",
            "rotation_data_by_arm",
            "operated_vs_non_operated",
            "male_vs_female",
            "dominant_vs_non_dominant",
            "operated_arm_subgroups",
            "percent_of_total_by_bin",
        ]

    def test_reports_paired_test_of_operated_vs_non_operated(self, out_path):
        operated = [row[0] for row in self.PARTICIPANTS]
        non_operated = [row[1] for row in self.PARTICIPANTS]

        p_value = self.read_statistic(
            out_path, "operated_vs_non_operated", "p-value")

        assert p_value == pytest.approx(
            stats.ttest_rel(operated, non_operated).pvalue)

    @pytest.mark.parametrize(
        "sheet, group_index, first_level",
        [
            pytest.param("male_vs_female", 2, "M", id="sex"),
            pytest.param("dominant_vs_non_dominant", 3, True, id="dominance"),
        ],
    )
    def test_reports_welch_test_of_operated_arm_groups(
        self,
        out_path,
        sheet,
        group_index,
        first_level,
    ):
        first = [
            row[0] for row in self.PARTICIPANTS
            if row[group_index] == first_level
        ]
        second = [
            row[0] for row in self.PARTICIPANTS
            if row[group_index] != first_level
        ]

        p_value = self.read_statistic(out_path, sheet, "p-value")

        assert p_value == pytest.approx(
            stats.ttest_ind(first, second, equal_var=False).pvalue)


class TestMain:
    """Tests for main."""

    def test_runs_statistics_and_plots_on_rebuilt_percent_heatmaps(self):
        """Percent heatmaps are rebuilt in case the pickle predates them."""
        calls = MagicMock()
        loaded = [MagicMock(name="loaded participant")]
        rebuilt = [MagicMock(name="rebuilt participant")]
        calls.read_pickle.return_value = loaded
        calls.add_percent_of_total_heatmaps.return_value = rebuilt

        with patch("pandas.read_pickle", calls.read_pickle), \
            patch("modules.statistics.add_percent_of_total_heatmaps",
                  calls.add_percent_of_total_heatmaps), \
            patch("modules.statistics.run_statistics",
                  calls.run_statistics), \
            patch("modules.plots.plot_rotation_rate_raincloud",
                  calls.plot_rotation_rate_raincloud):
            main()

        assert [name for name, _, _ in calls.mock_calls] == [
            "read_pickle",
            "add_percent_of_total_heatmaps",
            "run_statistics",
            "plot_rotation_rate_raincloud",
        ]
        calls.add_percent_of_total_heatmaps.assert_called_once_with(loaded)
        calls.run_statistics.assert_called_once_with(rebuilt)
        calls.plot_rotation_rate_raincloud.assert_called_once_with(rebuilt)
