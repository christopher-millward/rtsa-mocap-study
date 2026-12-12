"""Functions for helper functions used in the kinematics pipeline.

Author: Christopher Millward
"""
from dataclasses import dataclass
from typing import Literal
import numpy as np
import numpy.typing as npt
from schema import Heatmap, ParticipantDetails

# ----------------------------
# Constants
# ----------------------------

# Mapping of heatmap metric to the RotationData field that stores it.
HEATMAP_FIELDS: dict[str, str] = {
    "cumulative_rotation": "cumulative_rotation_heatmap",
    "rotation_rate": "rotation_rate_heatmap",
    "percent_of_total": "percent_of_total_heatmap",
}

SUMMARY_STATISTICS = ("mean", "median")


# ----------------------------
# Local-only classes
# ----------------------------
@dataclass
class HeatmapSummary:
    """Per-bin summary of a stack of heatmaps (one per participant).

    Attributes:
        statistic ('mean' | 'median'): The measure of central tendency used.
        n (int): Number of heatmaps (participants) summarized.
        center (npt.NDArray[np.float64]): Per-bin mean or median.
        sd (npt.NDArray[np.float64] | None): Per-bin sample SD (ddof=1).
            Only set when statistic is 'mean'.
        q1 (npt.NDArray[np.float64] | None): Per-bin 25th percentile. Only
            set when statistic is 'median'.
        q3 (npt.NDArray[np.float64] | None): Per-bin 75th percentile. Only
            set when statistic is 'median'.
    """
    statistic: Literal["mean", "median"]
    n: int
    center: npt.NDArray[np.float64]
    sd: npt.NDArray[np.float64] | None = None
    q1: npt.NDArray[np.float64] | None = None
    q3: npt.NDArray[np.float64] | None = None

    @property
    def spread(self) -> npt.NDArray[np.float64]:
        """Return the SD for a mean summary, or the IQR for a median summary."""
        if self.statistic == "mean":
            assert self.sd is not None
            return self.sd

        assert self.q1 is not None and self.q3 is not None
        return self.q3 - self.q1

    @property
    def spread_label(self) -> str:
        """Return the name of the spread measure ('SD' or 'IQR')."""
        return "SD" if self.statistic == "mean" else "IQR"


def create_rotation_matrices(
    data: npt.NDArray[np.float64],
    arm: str,
) -> npt.NDArray[np.float64]:
    """Extract a batch of 3x3 rotation matrices for a specified arm.

    The function operates on a 2D motion-capture array and slices the nine
    rotation values for the requested arm from every frame. Those nine values
    are reshaped into a 3x3 matrix for each frame, producing a vectorized
    stack of rotation matrices.

    Args:
        data (npt.NDArray[np.float64]): A 2D array with exactly 18 columns,
            where columns 0-8 contain left arm rotation data and columns
            9-17 contain right arm rotation data.
        arm (str): Arm identifier, either 'left' or 'right'.

    Returns:
        npt.NDArray[np.float64]: An array of 3x3 rotation matrices with shape
            (n_frames, 3, 3).

    Raises:
        ValueError: If arm is not 'left' or 'right'.
        ValueError: If the row does not contain enough values.
    """
    # Validate arm identifier
    if arm not in ['left', 'right']:
        raise ValueError(f"arm must be 'left' or 'right', got {arm}")

    # validate data shape
    data_array = np.asarray(data, dtype=np.float64)
    if data_array.ndim != 2 or data_array.shape[1] != 18:
        raise ValueError('Data must be a 2D array with exactly 18 columns.')

    # reject empty data
    if data_array.shape[0] == 0:
        raise ValueError("Data must be a 2D array with exactly 18 columns.")

    start_index = 0 if arm == 'left' else 9
    return data_array[:, start_index:start_index + 9].reshape(-1, 3, 3)


def convert_heatmap_to_degrees(heatmap: Heatmap) -> Heatmap:
    """Convert kinematics values in a heatmap from radians to degrees.

    Args:
        heatmap (Heatmap): The input heatmap with values in radians.

    Returns:
        Heatmap: The output heatmap with values in degrees.
    """

    deg_heatmap = Heatmap(
        bin_width=heatmap.bin_width,
        elevation_range_end=heatmap.elevation_range_end,
        poe_range_start=heatmap.poe_range_start,
        poe_range_end=heatmap.poe_range_end,
        elevation=np.degrees(heatmap.elevation),
        poe=np.degrees(heatmap.poe),
        ir_er=np.degrees(heatmap.ir_er),
        cumulative_motion=np.degrees(heatmap.cumulative_motion),
        sample_count=heatmap.sample_count
    )

    return deg_heatmap


def create_rotation_rate_heatmap(
    heatmap: Heatmap,
    mocap_duration: np.float64,
) -> Heatmap:
    """Create a degrees-per-hour heatmap from a cumulative degree heatmap.

    Args:
        heatmap: Cumulative rotation heatmap in degrees.
        mocap_duration: Total recording duration in hours.

    Returns:
        A new heatmap whose motion arrays contain degrees per hour.

    Raises:
        ValueError: If the duration is not positive.
    """
    if mocap_duration <= 0:
        raise ValueError("mocap_duration must be greater than zero")

    return Heatmap(
        bin_width=heatmap.bin_width,
        elevation_range_end=heatmap.elevation_range_end,
        poe_range_start=heatmap.poe_range_start,
        poe_range_end=heatmap.poe_range_end,
        elevation=heatmap.elevation / mocap_duration,
        poe=heatmap.poe / mocap_duration,
        ir_er=heatmap.ir_er / mocap_duration,
        cumulative_motion=heatmap.cumulative_motion / mocap_duration,
        sample_count=heatmap.sample_count.copy(),
    )


def _as_percent_of_total(
    values: npt.NDArray[np.float64],
    total: np.float64 | float,
    name: str,
) -> npt.NDArray[np.float64]:
    """Express each value as a percentage of a total.

    Args:
        values: Array of values to normalize.
        total: The total that corresponds to 100%.
        name: Name of the total, used in the error message.

    Returns:
        A new array of percentages.

    Raises:
        ValueError: If the total is missing or not positive.
    """
    if total is None or not total > 0:
        raise ValueError(f"{name} must be greater than zero, got {total}")

    return values / total * 100


def create_percent_of_total_heatmap(
    heatmap: Heatmap,
    trace_total: np.float64 | float,
) -> Heatmap:
    """Create a heatmap of the percentage of motion observed in each bin.

    cumulative_motion is normalized to trace_total, the total rotation of the
    arm. Each Euler component (elevation, poe, ir_er) is normalized to its own
    total across all bins, because the Euler components do not sum to the
    trace rotation angle. Every motion array of the result therefore sums to
    100.

    Args:
        heatmap: Cumulative rotation heatmap.
        trace_total: Total rotation of the arm, in the same units as the
            heatmap.

    Returns:
        A new heatmap whose motion arrays contain percentages of the total.

    Raises:
        ValueError: If trace_total, or the total of any Euler component, is
            not positive.
    """
    return Heatmap(
        bin_width=heatmap.bin_width,
        elevation_range_end=heatmap.elevation_range_end,
        poe_range_start=heatmap.poe_range_start,
        poe_range_end=heatmap.poe_range_end,
        elevation=_as_percent_of_total(
            heatmap.elevation, heatmap.elevation.sum(), "elevation total"),
        poe=_as_percent_of_total(
            heatmap.poe, heatmap.poe.sum(), "poe total"),
        ir_er=_as_percent_of_total(
            heatmap.ir_er, heatmap.ir_er.sum(), "ir_er total"),
        cumulative_motion=_as_percent_of_total(
            heatmap.cumulative_motion, trace_total, "trace_total"),
        sample_count=heatmap.sample_count.copy(),
    )


def add_percent_of_total_heatmaps(
    participant_details: list[ParticipantDetails],
) -> list[ParticipantDetails]:
    """Create the percent-of-total heatmap for every arm, in place.

    The percentages are derived only from each arm's stored
    cumulative_rotation_heatmap and trace_total. This allows results saved
    before percent_of_total_heatmap was added to the schema to be updated
    without re-running the kinematics pipeline.

    NOTE:   At this time, the function only modifies the humerothoracic data
            for each arm.

    Args:
        participant_details: Participant data with cumulative rotation
            heatmaps and trace totals.

    Returns:
        The same ParticipantDetails objects, with percent_of_total_heatmap set.
    """
    for participant in participant_details:
        for side in ["left", "right"]:
            rotation_data = getattr(participant, side).humerothoracic
            rotation_data.percent_of_total_heatmap = create_percent_of_total_heatmap(
                rotation_data.cumulative_rotation_heatmap,
                rotation_data.trace_total,
            )

    return participant_details


def stack_heatmaps(
    data: list[ParticipantDetails],
    side: Literal["operated", "non_operated"],
    value: Literal["cumulative_motion", "elevation", "poe", "ir_er"],
    motion_type: Literal["humerothoracic", "glenohumeral"],
    metric: Literal["cumulative_rotation",
                    "rotation_rate",
                    "percent_of_total"] = "cumulative_rotation",
) -> npt.NDArray[np.float64]:
    """Stack one heatmap array from every participant.

    Args:
        data: List of ParticipantDetails objects.
        side: The arm to use. The first arm in the list is used.
        value: The heatmap array to extract.
        motion_type: The type of motion to use.
        metric: Which heatmap to use (see HEATMAP_FIELDS).

    Returns:
        Array of shape (n_participants, n_elev_bins, n_poe_bins).
    """
    heatmap_field = HEATMAP_FIELDS[metric]
    heatmaps = []

    for participant in data:
        side_data = getattr(participant, side)[0]
        motion_data = getattr(side_data, motion_type)
        heatmap = getattr(getattr(motion_data, heatmap_field), value)

        heatmaps.append(heatmap)

    return np.stack(heatmaps, axis=0)


def summarize_heatmap_stack(
    stacked_heatmaps: npt.NDArray[np.float64],
    statistic: Literal["mean", "median"],
) -> HeatmapSummary:
    """Summarize a stack of heatmaps bin by bin, across participants.

    A mean is reported with its sample SD (ddof=1). A median is reported
    with its 25th and 75th percentiles.

    Args:
        stacked_heatmaps: Array of shape (n_participants, n_elev_bins,
            n_poe_bins), e.g. from stack_heatmaps.
        statistic: 'mean' or 'median'.

    Returns:
        HeatmapSummary holding the per-bin summary arrays.

    Raises:
        ValueError: If statistic is not 'mean' or 'median'.
        ValueError: If the stack is not a non-empty 3D array.
    """
    if statistic not in SUMMARY_STATISTICS:
        raise ValueError(
            f"statistic must be one of {SUMMARY_STATISTICS}, got {statistic!r}"
        )

    stack = np.asarray(stacked_heatmaps, dtype=np.float64)
    if stack.ndim != 3 or stack.shape[0] == 0:
        raise ValueError(
            "stacked_heatmaps must have shape (n_participants, n_elev_bins, "
            "n_poe_bins) with at least one participant"
        )

    n = stack.shape[0]

    if statistic == "mean":
        return HeatmapSummary(
            statistic=statistic,
            n=n,
            center=np.mean(stack, axis=0),
            sd=np.std(stack, axis=0, ddof=1),
        )

    q1, median, q3 = np.percentile(stack, [25, 50, 75], axis=0)
    return HeatmapSummary(
        statistic=statistic,
        n=n,
        center=median,
        q1=q1,
        q3=q3,
    )


def convert_all_heatmaps_to_degrees(
    participant_details: list[ParticipantDetails],
) -> list[ParticipantDetails]:
    """Convert all kinematics heatmaps from radians to degrees in place.

    NOTE:   At this time, the function only modified the humerothoracic heatmap 
            for each arm. If additional heatmaps are added to the 
            ParticipantDetails schema, this function will need to be updated 
            accordingly.

    Args:
        participant_details: Participant data containing heatmaps in radians.

    Returns:
        The same ParticipantDetails objects, with heatmaps converted to degrees.
    """
    for participant in participant_details:
        for side in ["left", "right"]:
            arm = getattr(participant, side)
            arm.humerothoracic.cumulative_rotation_heatmap = convert_heatmap_to_degrees(
                arm.humerothoracic.cumulative_rotation_heatmap
            )

    return participant_details
