# In Vivo RTSA Shoulder Motion Analysis

**Author:** Christopher Millward  
**Date:** May 2026

## Project Overview

This project analyzes three-dimensional shoulder kinematics data from a motion capture study. The goal is to quantify total rotational motion in the shoulders of participants with Reverse Total Shoulder Arthroplasty (RTSA) implants.

The analysis reads raw rotation matrices (3x3) and computes accumulated rotation angles, in radians, using the [trace formula](<https://en.wikipedia.org/wiki/Trace_(linear_algebra)>).

---

## Algorithm Workflow

```mermaid
---
title: Algorithm Flowchart
---
flowchart TD

   start[(All participant data loaded)]

   subgraph participants[For each participant]

      subgraph arms[For each arm]

         raw_data[Ingest the time series of rotation matrices representing the orientation of the humerus with respect to the sternum]

         traces[Calculate the amount of rotation observed between each sample]

         postures[Calculate instantaneous humerothoracic postures at each sample]

         subgraph regions[For each region of elevation x POE]
            slice[Select only data within the region]
            sum([Sum selected data to get region total])
         end

         cum_sum([Sum region totals to get cumulative total])
      end
   end

   start --> participants
   raw_data --> traces & postures
   traces --> slice
   postures --> slice
   slice --> sum

   sum --> cum_sum
```

## Mathematical Foundation

### Rotation Matrices and Angle Calculation

Each frame of motion capture data contains two 3×3 rotation matrices (one for each arm). These matrices encode the orientation of the humerus relative to a sensor placed on the sternum.

The rotation angle **θ** for a given rotation matrix **R** is calculated from the trace (sum of diagonal elements):

$$\theta = \arccos\left(\frac{\text{trace}(R) - 1}{2}\right)$$

**Key properties:**

- The result is always in the range [0, π] radians
- Trace values are clamped to [−1, 3] before arccos to handle numerical precision issues
- Total rotation is the sum of all rotation angles across all frames

### Plane of Elevation (POE) Convention

Humerothoracic postures are found with the ISB-recommended Y-X-Y Euler decomposition (G. Wu et al. (2005)): plane of elevation, elevation, then axial rotation. The plane of elevation follows the ISB convention for **both** arms:

| POE (degrees) | Arm direction                                      |
| ------------- | -------------------------------------------------- |
| 0             | Straight out to the side (abduction)               |
| 90            | Straight out in front (forward flexion)            |
| -90           | Straight out behind (backward flexion / extension) |
| ±180          | Across the body (cross-body adduction)             |

Values range from -180 to 180 degrees, so the heatmap POE bins run from -180 to 180.

The raw first Euler angle does not follow this convention, and differs between arms because the two humeral IMUs are mounted as mirror images. `_align_poe_with_isb` (`modules/kinematics.py`) maps the raw angle onto the ISB convention using the raw abduction and forward flexion angles of each arm, which are set in `RAW_POE_ANCHORS` (`config.py`). This also mirrors the left arm, so both arms share the same anatomical convention. Only the postural angles used to bin the data are affected; the trace and Euler rotation totals are unchanged.

### Input Data Format

Each motion capture file contains one row per frame with 18 numeric columns:

- Column 0: Datetime stamp
- Columns 1–9: Left arm rotation matrix elements (row-major: L00, L01, ..., L22)
- Columns 10–18: Right arm rotation matrix elements (row-major: R00, R01, ..., R22)

---

## Repository Structure

```
New Analysis/
├── README.md                          # This file
├── requirements.txt                   # Environment dependencies
├── pytest.ini                         # pytest configuration
├── dev.ipynb                          # Jupyter notebook for development and testing
├── main.py                            # (placeholder) Main analysis script
│
├── utils/                             # Utility modules
│   ├── data_loading.py                # Load participant metadata (Excel) and motion data (TSV)
│   │
│   ├── kinematics/                    # Shoulder kinematics calculations
│   │    ├── cumulative.py             # Calculate cumulative rotation across all axes (single value)
│   │    └── individual_axes.py        # Calculate rotation about each axis individually
│   │
│   └── visualizations.py              # (placeholder) Plotting functions
│
├── test/                              # Unit tests
│   ├── test_data_loading.py           # Tests for participant loading and motion data I/O
│   │
│   └── kinematics/                    # Shoulder kinematics calculations
│        ├── test_cumulative.py        # Tests for cumulative motion functions
│        └── test_individual_axes.py   # Tests for individual axis rotation functions
│
├── raw_data/
│   ├── participant_details.xlsx       # Metadata: participant info, RTSA/TSA status, age, dominance
│   └── 1_R_MATRICES .../              # Motion capture files (one per test session)
│
└── outputs/                           # Results and generated artifacts
```

---

## Key Modules and Functions

### `utils/data_loading.py`

**`load_participant_details(filepath)`**

- Reads an Excel file containing participant metadata.
- Returns a list of `ParticipantDetails` dictionaries.
- Validates that each participant has exactly one dominant-arm flag and no RTSA/TSA overlap on the same arm.

**`load_motion_capture_data(filename, data_dir='./raw_data')`**

- Loads motion capture data from a tab-delimited file (as a NumPy array).
- Expects 18 columns (left and right arm rotation matrices).
- Skips the first row (header).

### `utils/kinematics.py`

**`extract_rotation_matrix(row, arm)`**

- Extracts a 3×3 rotation matrix from a 1D row of motion data.
- `arm` is either `'L'` or `'R'`.

**`calculate_rotation_angle(rotation_matrix)`**

- Computes the rotation angle in radians for a single 3×3 matrix using the trace formula.

**`calculate_total_rotation(data, arm)`**

- Vectorized computation of total rotation for an arm across all frames.
- `data` is a 2D NumPy array (n_frames × 18).
- Returns the sum of all rotation angles in radians.

**`calculate_arm_rotations(data)`**

- High-level function that computes total rotation for both arms.
- Returns `(left_rotation, right_rotation)` in radians.

---

## Getting Started

### Requirements

This project was built using python version 3.12.13. The virtual environment was managed using Anaconda + requirements.txt. The below instructions assume you have python v 3.12 or later installed as well as anaconda.

### Setup

1. **Build environment**<br>
   Once you're in the project folder, create a virtual environment (using Conda or equivalent).

    ```bash
    conda create -n rtsa_mocap python=3.12
    ```

2. **Activate the environment**
    ```bash
    conda activate rtsa_mocap
    ```
3. **Install dependencies:**<br>
   Once activated, install the dependencies

    ```bash
    pip install -r requirements.txt
    ```

4. **Run your code**
   Now that the environment is set up and you're inside of it, you can run what ever scripts you wish.

### Usage Example

In the `dev.ipynb` notebook:

```python
from utils.data_loading import load_participant_details, load_motion_capture_data
from utils.kinematics import calculate_arm_rotations

# Load participant metadata
participants = load_participant_details('./raw_data/participant_details.xlsx')

# Get the first participant's filename
participant = participants[0]
filename = participant['filename']

# Load motion capture data for that participant
data = load_motion_capture_data(filename)

# Calculate total rotation for both arms
left_rotation, right_rotation = calculate_arm_rotations(data)

print(f"Left: {left_rotation:.2f} rad, Right: {right_rotation:.2f} rad")
```

---

## Testing

All code is tested using **pytest** with verbose output. To run tests:

```bash
# Run all tests
pytest

# Run a specific test file
pytest test/test_kinematics.py

# Run with verbose output (default)
pytest -v
```

The test suite includes:

- **Unit tests for data loading:** Participant metadata extraction, file I/O, validation rules.
- **Unit tests for kinematics:** Rotation matrix extraction, angle calculation, accumulation across frames.

Tests use mocked I/O to keep them fast and deterministic (no dependency on actual files).

---

## Input Data Formats

### Participant Details (Excel)

Columns:

- `fname`: Participant filename identifier
- `RTSA-R`, `RTSA-L`: Binary flags (1 = yes, 0 = no) for Reverse TSA on right/left
- `TSA-R`, `TSA-L`: Binary flags for total TSA
- `R-DOM`, `L-DOM`: Binary flags for dominant arm (exactly one must be 1)
- `Age`: Participant age in years

### Motion Capture Data (Tab-Delimited)

- **First row:** Header (skipped during load)
- **Remaining rows:** One frame per row
- **Columns 1–18:** Datetime stamp (skipped) + 18 numeric values for rotation matrices

---

## Next Steps / TODO

- Clean up README doc.
    - Add explanation of individual axis claclulations to mathematical foundation section
