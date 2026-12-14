# Quantifying In-Vivo Humerothoracic Motion After Reverse Total Shoulder Arthroplasty (RTSA)

**Analysis code for quantifying how much, and in which postures, the shoulders of RTSA patients moved during regular daily living.**

**Author:** Christopher Millward<br>
**Date:** December 2026

## Contents

1. [Project overview](#1-project-overview)
2. [Methods](#2-methods)
3. [Replicating the analysis](#3-replicating-the-analysis)
4. [Repository structure](#4-repository-structure)
5. [Researchers](#5-researchers)
6. [Citation](#6-citation)

## 1. Project overview

### Research objectives

Reverse total shoulder arthroplasty (RTSA) is widely used to restore function in patients with shoulder pathology, but little is known about how much the implant is actually _loaded and moved_ in daily life. This project analyzes long-duration, free-living humerus orientation data recorded with inertial measurement units (IMUs) to describe the **amount** and **distribution** of humerothoracic motion in people with a unilateral RTSA.

The analysis is **descriptive**. It does not try to explain why motion differs between participants. Specifically, it:

1. Quantifies the **cumulative rotation** (degrees) and **rotation rate** (degrees per hour of recording) of the humerus relative to the thorax, for every arm.
2. Maps **where in the shoulder's workspace** that motion occurs, by binning it by plane of elevation (POE) and elevation angle, and reports the percentage of each arm's motion found in each bin.
3. Compares rotation rate between:
    - operated vs. non-operated arms (within participant),
    - male vs. female operated arms,
    - operated arms where the RTSA is on the dominant vs. non-dominant side.

### Inclusion

Only participants with **exactly one RTSA and a native contralateral shoulder** are analyzed. Participants with no RTSA, bilateral RTSA, or any total shoulder arthroplasty (TSA) are excluded (see `main.py`).

## 2. Methods

### 2.1 Data

Each participant had one tab-delimited recording with a header row and one row per sample. The first column was a timestamp (`YYYY-MM-DD H:MM:SS AM/PM`). The remaining 18 columns held the orientation of the humerus on each side as a row-major 3×3 rotation matrix (columns 1–9: left; columns 10–18: right), in the sensor frame. Data were sampled at **10 Hz**.

Participant metadata (`participant_details.xlsx`) contains: `fname`, `RTSA-R`, `RTSA-L`, `TSA-R`, `TSA-L`, `R-DOM`, `L-DOM`, `Age`, `Sex` (binary flags are 1/0; exactly one dominance flag must be 1, and RTSA and TSA may not be on the same arm).

### 2.2 Processing pipeline

```mermaid
flowchart TD
    %% ---------- Nodes ----------
    inputs[(Participant details + mocap files)]
    select[Select unilateral-RTSA participants]

    subgraph loop["For each participant and each arm"]

        subgraph preprocessing["Preprocessing"]
            calibrate[IMU calibration]
            align[ISB axis alignment]
        end

        subgraph validation["Data validation"]
            validate[Orthonormality and determinant check]
        end

        subgraph kinematics["Kinematics analysis"]
            incremental[Determine incremental rotations between consecutive samples]
            posture[Determine instantaneous postures]
            binning[Assign each step to an elevation x POE bin]
            heatmap[Sum rotations per bin]
            derived[Rotation-rate and percent-of-total heatmaps]
        end

    end

    outputs[/Statistics workbook + figures/]

    %% ---------- Connections ----------
    inputs --> select
    select --> calibrate
    calibrate --> align
    align --> validate
    validate --> incremental & posture
    incremental --> heatmap
    posture --> binning
    binning --> heatmap
    heatmap --> derived
    derived --> outputs
```

**Step 1: Preprocessing** (`modules/data_preprocessing.py`)

1. _IMU calibration._ The mean orientation over the first 20 samples (the known calibration posture) is used to compute a correction rotation, which is left-multiplied onto every frame:

    $$
    R_{\text{corrected}} = R_{\text{corr}} \cdot R
    $$

2. _Axis alignment._ Matrices are re-expressed in the ISB coordinate system (Wu et al., 2005) using the axis map in `config.py` (`AXIS_MAP`):

    $$
    R_{\text{ISB}} = T \cdot R \cdot T^{\mathsf{T}}
    $$

3. _Validation._ Every matrix must be a proper rotation, satisfying orthonormality and a determinant of +1:

    $$
    R^{\mathsf{T}}R = I
    $$

    $$
    \det(R) = +1
    $$

    Both conditions must hold within a tolerance of:

    $$
    5 \times 10^{-4}
    $$

    The tolerances are defined by `ORTHONORMAL_TOLERANCE` and `DETERMINANT_TOLERANCE`, respectively. The pipeline raises an error if either condition is violated.
    **Step 2: Incremental rotations** (`modules/kinematics.py`)

The rotation between consecutive samples is

$$
R_{\Delta}[t] = R[t+1] \cdot R[t]^{\mathsf{T}}
$$

, giving `n − 1` incremental rotations per arm.

**Step 3: Rotation magnitude (trace formula)**

The angle of each incremental rotation is

$$

\theta = \arccos\left(\frac{\operatorname{trace}(R\_\Delta)-1}{2}\right)


$$

with the argument clipped to [−1, 1] for numerical safety. θ is always in [0, π]. Summing θ over all steps gives the arm's **cumulative rotation** — the total angular path of the humerus relative to the thorax, regardless of axis.

**Step 4: Rotation about anatomical axes (Euler decomposition)**

Each incremental rotation is also decomposed with the ISB-recommended intrinsic **Y-X-Y** sequence (Wu et al., 2005), which maps to the humerothoracic anatomical motions: _plane of elevation_ (first Y), _elevation_ (X), and _axial rotation, IR/ER_ (second Y). The absolute value of each component is summed independently, giving cumulative motion per axis. These per-axis totals do not sum to the trace-based total (the Euler components of a rotation are not additive in that sense), so each is normalized to its own total whenever percentages are reported.

**Step 5: Posture and workspace binning**

Each sample's absolute orientation is decomposed with the same Y-X-Y sequence to give the humerus's instantaneous posture:

- **Elevation:** `|angle| mod 180`, range [0°, 180°).
- **POE:** aligned to the ISB convention (see below), range [−180°, 180°).
- **Axial rotation:** `mod 360`, range [0°, 360°).

The workspace is divided into a grid of **20° × 20° bins** (elevation × POE; `Heatmap` in `schema.py`; the width must evenly divide the range). Each incremental rotation is assigned to the bin of the posture it **starts from**, and the cumulative trace rotation and the three Euler components are summed within each bin. Samples per bin are also recorded. Bins use inclusive lower and exclusive upper bounds.

**POE convention.** Following the ISB, POE is 0° at abduction, +90° at forward flexion, −90° at extension (backward flexion), and ±180° across the body. Because the two humeral IMUs are mounted as mirror images (see `resources/sensor_axis_diagram.pdf`), the raw first Euler angle differs between arms. `_align_poe_with_isb` maps it onto the ISB convention using per-arm anatomical anchors (`RAW_POE_ANCHORS` in `config.py`), which also mirrors the left arm so both arms share one convention. The anchors were confirmed against the data: the most common elevated postures lay between flexion and abduction for both arms. This alignment affects only the _binning_; trace and Euler totals are unchanged.

**Step 6: Derived heatmaps** (`modules/general_utilities.py`)

<table>
    <thead>
        <tr>
            <th>Heatmap</th>
            <th>Definition</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>Cumulative rotation</td>
            <td>Per-bin sum, converted from radians to degrees</td>
        </tr>
        <tr>
            <td>Rotation rate</td>
            <td>Cumulative rotation ÷ recording duration (degrees per hour)</td>
        </tr>
        <tr>
            <td>Percent of total</td>
            <td>Each bin ÷ the arm's total (trace total for cumulative rotation; each Euler component's own total for the per-axis arrays), so every array sums to 100%</td>
        </tr>
    </tbody>
</table>

An arm's **rotation rate** is its total cumulative rotation divided by the recording duration in hours.

### 2.3 Statistics (`modules/statistics.py`)

Descriptive statistics for each group: n, mean with 95% CI, SD, coefficient of variation, median, quartiles, range, skewness, and the Shapiro-Wilk p-value.

| Comparison                                    | Primary test   | Sensitivity check    |
| --------------------------------------------- | -------------- | -------------------- |
| Operated vs. non-operated (same participants) | Paired t-test  | Wilcoxon signed-rank |
| Male vs. female operated arms                 | Welch's t-test | Mann-Whitney U       |
| Dominant vs. non-dominant RTSA                | Welch's t-test | Mann-Whitney U       |

All tests are two-sided with α = 0.05, and **no multiple-comparison adjustment** is applied. A demographics summary table and per-bin percent-of-total tables (mean ± SD or median [Q1, Q3], selected by `PERCENT_OF_TOTAL_SUMMARY_STATISTIC` in `modules/statistics.py`) are also produced.

### 2.4 Outputs (`outputs/`)

| File                                     | Contents                                                                                                 |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `all_results.pkl`                        | Pickled per-participant results (all heatmaps and totals); the input for re-running statistics and plots |
| `statistics_output.xlsx`                 | Demographics, per-arm rotation data, all group comparisons, and per-bin percent-of-total tables          |
| `cumulative_motion_raincloud.png`        | Cumulative rotation by arm                                                                               |
| `rotation_rate_raincloud.png`            | Rotation rate by arm and by subgroup                                                                     |
| `operated_cumulative_motion_heatmap.png` | Operated-arm cumulative rotation across the workspace                                                    |
| `operated_rotation_rate_heatmap.png`     | Operated-arm rotation rate across the workspace                                                          |
| `operated_percent_of_total_heatmap.png`  | Operated-arm percentage of total rotation across the workspace                                           |

## 3. Replicating the analysis

### 3.1 Requirements

- Python 3.14.7
- Dependencies pinned in `requirements.txt` (NumPy, SciPy, pandas, matplotlib, seaborn, ptitprince, openpyxl, tqdm, pytest, …)

### 3.2 Set up the environment

```bash
conda create -n rtsa_mocap python=3.14.7
conda activate rtsa_mocap
pip install -r requirements.txt
```

### 3.3 Add the data

The participant data are not stored in this repository (`data/` is git-ignored). Place them as follows, or change the paths in `config.py`:

```
data/
└── raw_normalized_data/
    ├── participant_details.xlsx          # metadata (see §2.1)
    └── <fname> ...                       # one tab-delimited recording per participant, named as in the `fname` column
```

### 3.4 Run the full pipeline

From the project root:

```bash
python main.py
```

This loads and filters participants, runs preprocessing and kinematics for each arm (with a progress bar), saves `outputs/all_results.pkl`, writes `outputs/statistics_output.xlsx`, and saves all figures. The binning step is the slow part.

To re-run only the downstream steps from the saved results (no reprocessing of raw data):

```bash
python -m modules.statistics   # statistics workbook + rotation-rate raincloud
python -m modules.plots        # all figures
```

### 3.5 Adjust analysis settings

| Setting                                    | Location                          |
| ------------------------------------------ | --------------------------------- |
| Input/output paths                         | `config.py`                       |
| IMU → ISB axis mapping                     | `AXIS_MAP` in `config.py`         |
| POE anchors per arm                        | `RAW_POE_ANCHORS` in `config.py`  |
| Orthonormality / determinant tolerances    | `config.py`                       |
| Bin width and ranges                       | `Heatmap` defaults in `schema.py` |
| Percent-of-total summary (mean vs. median) | `modules/statistics.py`           |
| Figure size, palette, DPI                  | top of `modules/plots.py`         |

### 3.6 Run the tests

```bash
pytest
```

Unit tests in `test/` cover data loading and saving, preprocessing, kinematics, the schema, general utilities, and statistics.

---

## 4. Repository structure

```
New Analysis/
├── main.py                  # Runs the full pipeline
├── config.py                # Paths, tolerances, axis map, POE anchors
├── schema.py                # Heatmap, RotationData, ParticipantDetails data classes
├── requirements.txt
├── pytest.ini
│
├── modules/
│   ├── data_loading.py      # Participant metadata (Excel) and motion data (TSV)
│   ├── data_preprocessing.py# IMU calibration, ISB axis alignment, rotation-matrix validation
│   ├── kinematics.py        # Incremental rotations, trace + Y-X-Y decomposition, workspace binning
│   ├── general_utilities.py # Unit conversion, rotation-rate / percent-of-total heatmaps, stacking
│   ├── statistics.py        # Descriptives, group comparisons, Excel report
│   ├── plots.py             # Raincloud plots and heatmaps
│   ├── data_saving.py       # Pickle I/O
│   └── progress_bar.py      # Progress reporting
│
├── test/                    # pytest suite
├── notebooks/               # Exploratory and audit notebooks (data checks, development)
├── resources/               # Sensor axis diagram
└── outputs/                 # Results, statistics workbook, figures
```

The `notebooks/` folder documents data-quality audits (orthonormality, recording length, axis orientation) and development of individual pipeline steps; it is not needed to reproduce the results.

## 5. Researchers

<table>
    <thead>
        <tr>
            <th>Name</th>
            <th>Role</th>
            <th>Links</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>Christopher Millward</td>
            <td>Lead scientist & developer</td>
            <td>
                <a href="https://www.linkedin.com/in/christopher-millward/">LinkedIn</a><br>
               <a href="https://github.com/christopher-millward">Github</a><br>
                <a href="https://www.researchgate.net/profile/Christopher-Millward-2">ResearchGate</a>
            </td>
        </tr>
        <tr>
            <td>John B. Medley</td>
            <td>Co-author</td>
            <td>
                <a href="https://scholar.google.com/citations?user=AzBKSI8AAAAJ&hl=en">Google Scholar</a>
            </td>
        </tr>
        <tr>
            <td>G. Daniel G. Langohr</td>
            <td>Principal investigator</td>
            <td>
                <a href="https://www.eng.uwo.ca/mechanical/faculty/Langohr_D/index.html">Western University</a>
            </td>
        </tr>
    </tbody>
</table>

<br>

---

<div align="center">Christopher Millward, 2026</div>
