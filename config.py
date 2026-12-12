from pathlib import Path
# Directories
PROJ_ROOT = Path(__file__).resolve().parents[0]
DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw_normalized_data"
OUTPUTS_DIR = PROJ_ROOT / "outputs"

# Specific files
RAW_PARTICIPANT_DETAILS_PATH = RAW_DATA_DIR / "participant_details.xlsx"
RESULTS_PICKLE_PATH = OUTPUTS_DIR / "all_results.pkl"
RESULTS_HEATMAP_CSV_PATH = OUTPUTS_DIR / "heatmap_results_data.csv"

CUMULATIVE_MOTION_RAINCLOUD_PATH = OUTPUTS_DIR / "cumulative_motion_raincloud.png"
OPERATED_CUMULATIVE_MOTION_HEATMAP_PATH = OUTPUTS_DIR / "operated_cumulative_motion_heatmap.png"
ROTATION_RATE_RAINCLOUD_PATH = OUTPUTS_DIR / "rotation_rate_raincloud.png"
OPERATED_ROTATION_RATE_HEATMAP_PATH = OUTPUTS_DIR / "operated_rotation_rate_heatmap.png"
OPERATED_PERCENT_OF_TOTAL_HEATMAP_PATH = OUTPUTS_DIR / "operated_percent_of_total_heatmap.png"
OPERATED_SUBGROUP_RAINCLOUD_PATH = OUTPUTS_DIR / "operated_rotation_rate_subgroup_raincloud.png"
STATISTICS_OUTPUT_PATH = OUTPUTS_DIR / "statistics_output.xlsx"

# Analysis and Testing Parameters
ORTHONORMAL_TOLERANCE = 5e-4
DETERMINANT_TOLERANCE = 5e-4
SMALLEST_CLINICALLY_RELEVANT_ANGLE = 1e-3
TEST_PRECISION_TOLERANCE = 1e-9
TEST_SINGULARITY_TOLERANCE = 1e-7

# Axis Map
"""
Mapping of the IMU axes to the ISB axes, along with the sign of the 
transformation. 

The keys are the IMU axes, and the values are tuples containing the 
corresponding ISB axis and the sign of the transformation. For example, the
entry "x": ("z", 1) means that the IMU's x-axis corresponds to the ISB's 
z-axis with a positive sign, while "y": ("y", -1) means that the IMU's 
y-axis corresponds to the ISB's y-axis with a negative sign.

This mapping is used to transform rotation matrices from the IMU coordinate 
system to the ISB coordinate system.
"""
AXIS_MAP: dict[str, tuple[str, int]] = {
    "x": ("z", 1),
    "y": ("y", -1),
    "z": ("x", 1),
}

# Plane of Elevation (POE) Anatomical Anchors
"""
The raw plane of elevation (POE) angle, in degrees, at which each arm points
straight out to the side (abduction) and straight out in front (forward
flexion).

"Raw" refers to the first angle of the Y-X-Y decomposition of the preprocessed
rotation matrices (see `modules.kinematics._get_postural_angles`), before it
is aligned with the ISB convention. The ISB defines POE such that 0 degrees is
abduction, 90 degrees is forward flexion, -90 degrees is backward flexion
(extension), and the values range from -180 to 180 degrees (G. Wu et al.
(2005)). These anchors are used to map the raw POE angles onto that convention.

The anchors are defined separately for each arm because the two humeral IMUs
are mounted as mirror images of each other (see
`/resources/sensor_axis_diagram.pdf`). Both sensors' z-axes point laterally,
but their x-axes point in opposite anterior/posterior directions. As a result,
abduction is found at the same raw angle on both arms, but forward flexion is
found on opposite sides of it. This was confirmed with the processed data: the
most common elevated postures (between flexion and abduction) were found
between raw POE 0 and 90 degrees for right arms, and between raw POE 90 and
180 degrees for left arms, regardless of which arm was operated on.

Applying the anchors also mirrors the left arm's POE so that, as recommended by
the ISB, both arms share the same anatomical convention.
"""
RAW_POE_ANCHORS: dict[str, dict[str, float]] = {
    "right": {"abduction": 90.0, "forward_flexion": 0.0},
    "left": {"abduction": 90.0, "forward_flexion": 180.0},
}