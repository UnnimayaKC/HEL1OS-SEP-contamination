# HEL1OS SEP Contamination Detection and Cross-Validation Pipeline

A Python pipeline for the automated detection of **Solar Energetic Particle (SEP) contamination** in **HEL1OS Level-1 hard X-ray observations**, with optional cross-validation using **ASPEX/STEPS** particle measurements from **Aditya-L1**.

---

## Overview

Energetic particles accelerated during solar flares and coronal mass ejections can interact with the HEL1OS detectors and produce count-rate enhancements that are difficult to distinguish from genuine hard X-ray photons at the raw data level.

This pipeline identifies SEP-contaminated intervals in HEL1OS observations by

* preprocessing HEL1OS Level-1 light curves,
* removing solar flare intervals using GOES flare information,
* estimating the quiet-period background,
* detecting sustained count-rate enhancements, and
* optionally validating the detected events using independent ASPEX/STEPS particle measurements.

The final product is a scientifically validated catalog of SEP-contaminated intervals that can be used during HEL1OS scientific analysis.

---

## Features

* Automated HEL1OS Level-1 light curve preprocessing
* GOES flare removal
* Continuous cadence generation
* Data-gap identification and interpolation
* Quiet-period background estimation
* Automatic SEP contamination detection
* Event grouping and quality filtering
* Optional cross-validation using ASPEX/STEPS IM and PS-Outer data
* Generation of validation plots and summary tables
* Interactive command-line interface

---

## Repository Structure

```
.
├── run_pipeline.py
├── HEL1OS_preprocessing.py
├── HEL1OS_SEP_detection.py
├── GOES_Flarelist.py
├── STEPS_load_data_reader.py
├── Cross_validation.py
├── GOES_Flarelist/
├── steps_ps/
├── steps_im/
├── README.md
└── User_Manual.pdf
```

---

# Installation


## Install dependencies

```bash
pip install numpy pandas matplotlib scipy scikit-learn astropy sunpy spacepy
```

---

# Required Input Data

The pipeline requires four datasets.

| Dataset                     | Format |
| --------------------------- | ------ |
| HEL1OS Level-1 light curves | FITS   |
| GOES flare catalog          | CSV    |
| ASPEX/STEPS IM              | CDF    |
| ASPEX/STEPS PS-Outer        | CDF    |

### HEL1OS directory

```
2025/
└── 06/
    └── HLS_XXXXXXXX_lev1_V111/
        ├── cdte/
        │   ├── lightcurve_cdte1.fits
        │   └── lightcurve_cdte2.fits
        └── czt/
            ├── lightcurve_czt1.fits
            └── lightcurve_czt2.fits
```

### GOES flare list

```
GOES_Flarelist/
└── GOES_combined.csv
```

Generate this file using

```
GOES_Flarelist.py
```

### ASPEX/STEPS data

```
Data_directory/
├── steps_im/
└── steps_ps/
```

---

# Running the Pipeline

Execute

```bash
python run_pipeline.py
```

The pipeline launches an interactive command-line interface and guides the user through all required inputs.

Default values are available for most parameters and can be accepted by pressing **Enter**.

---

# Recommended Parameters

The algorithm has been validated using

| Parameter         | Recommended value |
| ----------------- | ----------------- |
| Detector          | CZT               |
| Energy band       | 80–150 keV        |
| Temporal bin size | 60 s              |
| Threshold         | μ + 3σ            |

Other detector and energy-band combinations may be used for exploratory analyses but have not yet been fully validated.

---

# Pipeline Workflow

```
HEL1OS FITS Files
        │
        ▼
Preprocessing
        │
        ▼
GOES Flare Removal
        │
        ▼
Continuous Cadence Generation
        │
        ▼
Gap Identification & Interpolation
        │
        ▼
Savitzky-Golay Smoothing
        │
        ▼
Quiet-Period Background Estimation
        │
        ▼
SEP Event Detection
        │
        ▼
Event Filtering
        │
        ▼
SEP Catalog
        │
        ▼
Cross-validation using ASPEX/STEPS
        │
        ▼
Final Validated SEP Catalog
```

---

# Outputs

The pipeline produces

* Rebinned light curves
* Intermediate CSV files
* SEP contamination catalog
* Cross-validation summary table
* Validation figures
* Diagnostic plots

The SEP catalog contains

* Event start time
* Event end time
* Event duration

---

# Cross-validation

Detected HEL1OS SEP intervals can be validated using

* ASPEX/STEPS Intermediate (IM)
* ASPEX/STEPS Parker Spiral Outer (PS-Outer)

The validation module

* reads CDF particle data,
* extracts user-selected energy channels,
* identifies significant particle flux enhancements,
* computes validation scores, and
* generates event-specific comparison plots.

---

# Recommended Usage

For reliable results, users are advised to

* use continuous observation periods,
* analyse at least six months of data,
* use the validated CZT 80–150 keV configuration,
* use a 60-second temporal bin size, and
* follow the threshold recommendations provided by the pipeline.

---

# Limitations

Current limitations include

* Background estimation assumes a quasi-static background.
* The algorithm has been validated primarily for CZT 80–150 keV observations with a 60-second cadence.
* Detection performance may vary for datasets with significantly different background characteristics.

---

# Future Development

Planned improvements include

* Adaptive background estimation
* Improved handling of discontinuous observations
* Support for additional detectors and energy bands
* Greater flexibility in user-defined analysis parameters

---

# Documentation

A detailed description of the methodology, workflow, algorithms, input data, and outputs is available in the accompanying **User Manual**.

---

# Citation

If you use this software in scientific work, please cite the publication describing the HEL1OS SEP contamination detection methodology.

---

# Author

**Unnimaya K C**

U R Rao Satellite Centre (URSC)

Indian Space Research Organisation (ISRO)

---

# Acknowledgements

This work was developed as part of the HEL1OS payload scientific data analysis activities under the Aditya-L1 mission.

---


