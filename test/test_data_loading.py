from pathlib import Path
from datetime import time
from unittest.mock import patch
from config import RAW_DATA_DIR

import pandas as pd
import pytest
import numpy as np
from schema import ArmRotationDetails, ParticipantDetails
from modules.data_loading import (
    _get_first_entry_time,
    load_motion_capture_data,
    load_participant_details
)

TEST_START_TIME = time(15, 4, 5)

# ----------------------------
# Helper Functions
# ----------------------------


def _frame(rows):
    """Build a DataFrame that mimics the Excel sheet structure."""
    return pd.DataFrame(rows)


def _load_from_rows(rows):
    """Run the loader against an in-memory frame and return the parsed rows."""
    frame = _frame(rows)

    with patch("pandas.read_excel", return_value=frame) as mock_read_excel, \
        patch("modules.data_loading._get_first_entry_time",
              return_value=TEST_START_TIME):
        participants = load_participant_details(Path("fake-path.xlsx"))

    mock_read_excel.assert_called_once_with(Path("fake-path.xlsx"))
    return participants


class TestGetFirstEntryTime:
    def test_should_return_time_from_first_data_row(self, tmp_path):
        filepath = tmp_path / "motion_capture.tsv"
        filepath.write_text(
            "Timestamp\tValue\n"
            "2016-05-10 3:04:05 PM\t1.0\n"
            "2016-05-10 3:04:06 PM\t2.0\n",
            encoding="utf-8",
        )

        result = _get_first_entry_time(filepath)

        assert result == time(15, 4, 5)

    def test_should_raise_value_error_for_invalid_datetime(self, tmp_path):
        filepath = tmp_path / "motion_capture.tsv"
        filepath.write_text(
            "Timestamp\tValue\n"
            "not-a-datetime\t1.0\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError):
            _get_first_entry_time(filepath)

    def test_should_return_none_when_file_does_not_exist(self, tmp_path):
        """A missing recording gives a missing start time, not midnight."""
        filepath = tmp_path / "missing_motion_capture.tsv"

        result = _get_first_entry_time(filepath)

        assert result is None


# ----------------------------
# Tests
# ----------------------------
class TestLoadParticipantDetails:
    @pytest.mark.parametrize(
        "filepath",
        [
            pytest.param("fake-path.xlsx", id="string"),
            pytest.param(Path("fake-path.xlsx"), id="path"),
        ],
    )
    def test_should_accept_string_or_path_filepath(self, filepath):
        frame = _frame(
            [
                {
                    "fname": "participant-a",
                    "RTSA-R": 0,
                    "RTSA-L": 0,
                    "TSA-R": 0,
                    "TSA-L": 0,
                    "R-DOM": 1,
                    "L-DOM": 0,
                    "Age": 74,
                    "Sex": "F",
                }
            ]
        )

        with patch("pandas.read_excel", return_value=frame) as mock_read_excel, \
            patch("modules.data_loading._get_first_entry_time",
                  return_value=TEST_START_TIME):
            participants = load_participant_details(filepath)

        mock_read_excel.assert_called_once_with(Path(filepath))
        assert participants[0].filename == "participant-a"

    # RTSA side is derived from the pair of shoulder-flag columns.
    @pytest.mark.parametrize(
        ("rtsa_r", "rtsa_l", "expected"),
        [
            pytest.param(1, 1, "both", id="both"),
            pytest.param(1, 0, "right", id="right"),
            pytest.param(0, 1, "left", id="left"),
            pytest.param(0, 0, None, id="none"),
            pytest.param(None, None, None, id="missing"),
            pytest.param(float("nan"), 1, "left", id="nan-and-left"),
            pytest.param(2, 0, None, id="unexpected-nonbinary"),
        ],
    )
    def test_should_map_rtsa_side(self, rtsa_r, rtsa_l, expected):
        participants = _load_from_rows(
            [
                {
                    "fname": "participant-a",
                    "RTSA-R": rtsa_r,
                    "RTSA-L": rtsa_l,
                    "TSA-R": 0,
                    "TSA-L": 0,
                    "R-DOM": 1,
                    "L-DOM": 0,
                    "Age": 74,
                    "Sex": "F",
                }
            ]
        )

        assert participants[0].rtsa_side == expected

    # TSA side uses the same mapping rules as RTSA.
    @pytest.mark.parametrize(
        ("tsa_r", "tsa_l", "expected"),
        [
            pytest.param(1, 1, "both", id="both"),
            pytest.param(1, 0, "right", id="right"),
            pytest.param(0, 1, "left", id="left"),
            pytest.param(0, 0, None, id="none"),
            pytest.param(None, None, None, id="missing"),
            pytest.param(float("nan"), 1, "left", id="nan-and-left"),
            pytest.param("yes", 0, None, id="unexpected-string"),
        ],
    )
    def test_should_map_tsa_side(self, tsa_r, tsa_l, expected):
        participants = _load_from_rows(
            [
                {
                    "fname": "participant-b",
                    "RTSA-R": 0,
                    "RTSA-L": 0,
                    "TSA-R": tsa_r,
                    "TSA-L": tsa_l,
                    "R-DOM": 1,
                    "L-DOM": 0,
                    "Age": 74,
                    "Sex": "F",
                }
            ]
        )

        assert participants[0].tsa_side == expected

    # Dominant arm is a hard validation: exactly one of the two flags must be set.
    @pytest.mark.parametrize(
        ("r_dom", "l_dom", "expected"),
        [
            pytest.param(1, 0, "right", id="right"),
            pytest.param(0, 1, "left", id="left")
        ],
    )
    def test_should_map_dominant_arm(self, r_dom, l_dom, expected):
        participants = _load_from_rows(
            [
                {
                    "fname": "participant-c",
                    "RTSA-R": 0,
                    "RTSA-L": 0,
                    "TSA-R": 0,
                    "TSA-L": 0,
                    "R-DOM": r_dom,
                    "L-DOM": l_dom,
                    "Age": 74,
                    "Sex": "F",
                }
            ]
        )

        assert participants[0].dominant_arm == expected

    def test_should_preserve_sex(self):
        participants = _load_from_rows(
            [
                {
                    "fname": "participant-sex",
                    "RTSA-R": 0,
                    "RTSA-L": 0,
                    "TSA-R": 0,
                    "TSA-L": 0,
                    "R-DOM": 1,
                    "L-DOM": 0,
                    "Age": 74,
                    "Sex": "F",
                }
            ]
        )

        assert participants[0].sex == "F"

    @pytest.mark.parametrize(
        ("rtsa_r", "rtsa_l", "r_dom", "expected"),
        [
            pytest.param(1, 0, 1, True, id="right-rtsa-right-dominant"),
            pytest.param(1, 0, 0, False, id="right-rtsa-left-dominant"),
            pytest.param(0, 1, 1, False, id="left-rtsa-right-dominant"),
            pytest.param(0, 1, 0, True, id="left-rtsa-left-dominant"),
            pytest.param(1, 1, 1, True, id="bilateral-rtsa-right-dominant"),
            pytest.param(1, 1, 0, True, id="bilateral-rtsa-left-dominant"),
            pytest.param(0, 0, 1, None, id="no-rtsa"),
        ],
    )
    def test_should_map_rtsa_on_dominant_arm(
        self, rtsa_r, rtsa_l, r_dom, expected
    ):
        participants = _load_from_rows(
            [
                {
                    "fname": "participant-rtsa-dominance",
                    "RTSA-R": rtsa_r,
                    "RTSA-L": rtsa_l,
                    "TSA-R": 0,
                    "TSA-L": 0,
                    "R-DOM": r_dom,
                    "L-DOM": 1 - r_dom,
                    "Age": 74,
                }
            ]
        )

        assert participants[0].rtsa_on_dominant_arm is expected

    @pytest.mark.parametrize(
        ("r_dom", "l_dom"),
        [
            pytest.param(1, 1, id="both-set"),
            pytest.param(0, 0, id="neither-set"),
            pytest.param(None, None, id="missing"),
            pytest.param(float("nan"), float("nan"), id="nan-and-nan"),
            pytest.param("unexpected", 0, id="unexpected-string"),
        ],
    )
    def test_should_reject_invalid_dominant_arm_flags(self, r_dom, l_dom):
        with pytest.raises(ValueError, match="exactly one dominant arm flag"):
            _load_from_rows(
                [
                    {
                        "fname": "participant-d",
                        "RTSA-R": 0,
                        "RTSA-L": 0,
                        "TSA-R": 0,
                        "TSA-L": 0,
                        "R-DOM": r_dom,
                        "L-DOM": l_dom,
                        "Age": 74,
                        "Sex": "F",
                    }
                ]
            )

    @pytest.mark.parametrize(
        ("filename", "age"),
        [
            pytest.param("participant-d", 74, id="expected-values"),
            pytest.param("participant-e", "74", id="string-age"),
            pytest.param("participant-f", None, id="missing-age"),
        ],
    )
    def test_should_preserve_filename_and_age(self, filename, age):
        participants = _load_from_rows(
            [
                {
                    "fname": filename,
                    "RTSA-R": 0,
                    "RTSA-L": 0,
                    "TSA-R": 0,
                    "TSA-L": 0,
                    "R-DOM": 1,
                    "L-DOM": 0,
                    "Age": age,
                    "Sex": "F",
                }
            ]
        )

        assert participants[0].filename == filename
        assert participants[0].age == age
        assert participants[0].start_time == TEST_START_TIME

    def test_should_initialize_nested_arm_rotation_details_to_expected_values(self):
        participants = _load_from_rows(
            [
                {
                    "fname": "participant-rotations",
                    "RTSA-R": 0,
                    "RTSA-L": 0,
                    "TSA-R": 0,
                    "TSA-L": 0,
                    "R-DOM": 1,
                    "L-DOM": 0,
                    "Age": 74,
                }
            ]
        )

        participant = participants[0]
        left = participant.left.humerothoracic.cumulative_rotation_heatmap

        assert left.bin_width == 20
        assert left.elevation_range_end == 180
        assert left.poe_range_start == -180
        assert left.poe_range_end == 180
        np.testing.assert_array_equal(left.elevation, np.empty((0, 0)))
        np.testing.assert_array_equal(left.poe, np.empty((0, 0)))
        np.testing.assert_array_equal(left.ir_er, np.empty((0, 0)))
        np.testing.assert_array_equal(
            left.sample_count, np.empty((0, 0), dtype=np.int64))

    @pytest.mark.parametrize("op_side", ["left", "right"])
    def test_should_allow_dynamic_side_access_for_arm_metrics(self, op_side):
        participants = _load_from_rows(
            [
                {
                    "fname": "participant-op-side",
                    "RTSA-R": 0,
                    "RTSA-L": 0,
                    "TSA-R": 0,
                    "TSA-L": 0,
                    "R-DOM": 1,
                    "L-DOM": 0,
                    "Age": 74,
                }
            ]
        )

        participant = participants[0]
        side_obj: ArmRotationDetails = getattr(participant, op_side)
        side_obj.humerothoracic.trace_total = np.float64(1.23)

        assert side_obj.humerothoracic.trace_total == 1.23
        assert side_obj.humerothoracic.rotation_rate is None

    def test_mocap_duration_defaults_to_none(self):
        participants = _load_from_rows(
            [
                {
                    "fname": "participant-mocap-duration",
                    "RTSA-R": 0,
                    "RTSA-L": 0,
                    "TSA-R": 0,
                    "TSA-L": 0,
                    "R-DOM": 1,
                    "L-DOM": 0,
                    "Age": 74,
                }
            ]
        )

        assert participants[0].mocap_duration is None

    def test_should_use_independent_left_and_right_arm_dictionaries(self):
        participants = _load_from_rows(
            [
                {
                    "fname": "participant-independent-arms",
                    "RTSA-R": 0,
                    "RTSA-L": 0,
                    "TSA-R": 0,
                    "TSA-L": 0,
                    "R-DOM": 1,
                    "L-DOM": 0,
                    "Age": 74,
                }
            ]
        )

        participant = participants[0]
        participant.left.glenohumeral.trace_total = np.float64(2.5)

        assert participant.left.glenohumeral.trace_total == np.float64(2.5)
        assert participant.right.glenohumeral.trace_total is None

    @pytest.mark.parametrize(
        ("rtsa_r", "rtsa_l", "tsa_r", "tsa_l"),
        [
            pytest.param(1, 0, 1, 0, id="right-right"),
            pytest.param(0, 1, 0, 1, id="left-left"),
            pytest.param(1, 1, 0, 1, id="both-left"),
            pytest.param(0, 1, 1, 1, id="left-both"),
        ],
    )
    def test_should_reject_same_arm_rtsa_and_tsa(
        self, rtsa_r, rtsa_l, tsa_r, tsa_l
    ):
        with pytest.raises(ValueError, match="RTSA and TSA on the same arm"):
            _load_from_rows(
                [
                    {
                        "fname": "participant-e",
                        "RTSA-R": rtsa_r,
                        "RTSA-L": rtsa_l,
                        "TSA-R": tsa_r,
                        "TSA-L": tsa_l,
                        "R-DOM": 1,
                        "L-DOM": 0,
                        "Age": 74,
                    }
                ]
            )

    def test_should_return_empty_list_for_empty_input(self):
        assert _load_from_rows([]) == []

    @pytest.mark.parametrize(
        ("rtsa_side", "operated_attrs", "non_operated_attrs"),
        [
            ("left", ["left"], ["right"]),
            ("right", ["right"], ["left"]),
            ("both", ["left", "right"], []),
            (None, [], []),
        ],
    )
    def test_operated_and_non_operated_properties_initialize(
        self,
        rtsa_side,
        operated_attrs,
        non_operated_attrs,
    ):
        """Test that operated and non_operated return the correct arms."""
        left = ArmRotationDetails()
        left.humerothoracic.trace_total = np.float64(111.0)

        right = ArmRotationDetails()
        right.humerothoracic.trace_total = np.float64(222.0)

        participant_details = ParticipantDetails(
            filename=Path("foo"),
            age=42,
            left=left,
            right=right,
            rtsa_side=rtsa_side,
            tsa_side=None,
            dominant_arm=None,
            sex="F",
            start_time=time(0, 0, 0),
        )

        expected_operated = [
            getattr(participant_details, attr)
            for attr in operated_attrs
        ]
        expected_non_operated = [
            getattr(participant_details, attr)
            for attr in non_operated_attrs
        ]
        assert participant_details.operated == expected_operated
        assert participant_details.non_operated == expected_non_operated

        if rtsa_side == "left":
            assert participant_details.operated[0].humerothoracic.trace_total == 111.0
            assert participant_details.non_operated[0].humerothoracic.trace_total == 222.0
        elif rtsa_side == "right":
            assert participant_details.operated[0].humerothoracic.trace_total == 222.0
            assert participant_details.non_operated[0].humerothoracic.trace_total == 111.0
        elif rtsa_side == "both":
            assert participant_details.operated[0].humerothoracic.trace_total == 111.0
            assert participant_details.operated[1].humerothoracic.trace_total == 222.0
            assert participant_details.non_operated == []
        elif rtsa_side == None:
            assert participant_details.operated == []
            assert participant_details.non_operated == []

    @pytest.mark.parametrize("rtsa_side", ["left", "right"])
    def test_operated_and_non_operated_update_when_arm_changes(
        self,
        rtsa_side,
    ):
        """Test that operated/non_operated dynamically reference updated arms."""
        left = ArmRotationDetails()
        left.humerothoracic.trace_total = np.float64(111.0)

        right = ArmRotationDetails()
        right.humerothoracic.trace_total = np.float64(222.0)

        participant_details = ParticipantDetails(
            filename=Path("foo"),
            age=42,
            left=left,
            right=right,
            rtsa_side=rtsa_side,
            tsa_side=None,
            dominant_arm=None,
            sex="F",
            start_time=time(0, 0, 0),
        )

        new_left = ArmRotationDetails()
        new_right = ArmRotationDetails()

        participant_details.left = new_left
        participant_details.right = new_right

        if rtsa_side == "left":
            assert participant_details.operated == [new_left]
            assert participant_details.non_operated == [new_right]
        else:
            assert participant_details.operated == [new_right]
            assert participant_details.non_operated == [new_left]

        assert participant_details.left.humerothoracic.trace_total == None
        assert participant_details.right.humerothoracic.trace_total == None

    @pytest.mark.parametrize(
        ("rtsa_side", "expected_operated"),
        [
            ("left", "left"),
            ("right", "right"),
            ("both", "both"),
            (None, None),
        ],
    )
    def test_operated_updates_when_rtsa_side_changes(
        self,
        rtsa_side,
        expected_operated,
    ):
        """Test that operated updates when rtsa_side changes."""
        left = ArmRotationDetails()
        left.humerothoracic.trace_total = np.float64(111.0)

        right = ArmRotationDetails()
        right.humerothoracic.trace_total = np.float64(222.0)

        participant_details = ParticipantDetails(
            filename=Path("foo"),
            age=42,
            left=left,
            right=right,
            rtsa_side="left",
            tsa_side=None,
            dominant_arm=None,
            sex="F",
            start_time=time(0, 0, 0),
        )

        participant_details.rtsa_side = rtsa_side

        if expected_operated == "left":
            assert participant_details.operated == [participant_details.left]
            assert participant_details.operated[0].humerothoracic.trace_total == 111.0
        elif expected_operated == "right":
            assert participant_details.operated == [participant_details.right]
            assert participant_details.operated[0].humerothoracic.trace_total == 222.0
        elif expected_operated == "both":
            assert participant_details.operated == [
                participant_details.left,
                participant_details.right,
            ]
            assert participant_details.operated[0].humerothoracic.trace_total == 111.0
            assert participant_details.operated[1].humerothoracic.trace_total == 222.0
        else:
            assert participant_details.operated == []


class TestLoadMotionCaptureData:
    @pytest.mark.parametrize(
        "filename",
        [
            pytest.param("participant-a.tsv", id="string"),
            pytest.param(Path("participant-a.tsv"), id="path"),
        ],
    )
    def test_should_use_filename_and_default_params(self, filename):
        expected = pd.DataFrame([[1.0, 2.0]])

        with patch("numpy.loadtxt", return_value=expected) as mock_loadtxt:
            result = load_motion_capture_data(filename)

        assert result is expected
        mock_loadtxt.assert_called_once_with(
            RAW_DATA_DIR / Path(filename),
            delimiter="\t",
            skiprows=1,
            usecols=range(1, 19),
        )

    @pytest.mark.parametrize(
        ("filename", "data_dir"),
        [
            pytest.param("participant-b.tsv",
                         "./custom_dir", id="string-string"),
            pytest.param(Path("participant-b.tsv"),
                         Path("./custom_dir"), id="path-path"),
            pytest.param(Path("participant-b.tsv"),
                         "./custom_dir", id="path-string"),
            pytest.param("participant-b.tsv",
                         Path("./custom_dir"), id="string-path"),
        ],
    )
    def test_should_allow_custom_data_directory(self, filename, data_dir):
        expected = pd.DataFrame([[3.0, 4.0]])

        with patch("numpy.loadtxt", return_value=expected) as mock_loadtxt:
            result = load_motion_capture_data(filename, data_dir=data_dir)

        assert result is expected
        mock_loadtxt.assert_called_once_with(
            Path(data_dir) / Path(filename),
            delimiter="\t",
            skiprows=1,
            usecols=range(1, 19),
        )
