# ProtoDUNE NP02 Raw Data Analysis

Python-based raw data analysis for the ProtoDUNE Vertical Drift (NP02) detector, focusing on WIBEth frame decoding, channel mapping, ADC waveforms, channel noise, event displays and signal characterisation.

## 1. Software Environment Setup

The analysis requires access to the DUNE DAQ software through CVMFS and a machine with access to the raw data.

### Initialise CVMFS

```bash
source /cvmfs/dunedaq.opensciencegrid.org/tools/dbt/v8.13.1/env.sh
```

### Create a DUNE DAQ Work Area

List the available software releases:

```bash
dbt-create -l
```

Create a work area:

```bash
dbt-create fddaq-v5.5.0-a9-1 np02_work
```

### Activate the Environment

```bash
cd np02_work
source env.sh
```

The environment must be activated in every new terminal session.

Verify the required DUNE packages:

```bash
python -c "import hdf5libs, rawdatautils, detchannelmaps, fddetdataformats"
```

Install SciPy if it is not already available:

```bash
python -m pip install --target "$PWD/python_deps" scipy==1.15.3 --no-deps
export PYTHONPATH="$PWD/python_deps:$PYTHONPATH"
```

## 2. Clone the Repository

```bash
git clone https://github.com/Krishna17-bit/ProtoDUNE-NP02-Analysis.git
cd ProtoDUNE-NP02-Analysis
```

## 3. Raw Data File

The current analysis uses ProtoDUNE NP02 run 045097.

The input file is located at:

```text
/unix/dune/asztuc/data/np02vd_raw_run045097_0013_df-s02-d0_dw_0_20260818T105142.hdf5.copied
```

### Dataset Information

| Parameter | Value |
|---|---|
| Detector | ProtoDUNE Vertical Drift (NP02) |
| Run number | 045097 |
| File number | 0013 |
| Trigger records | 19 |
| CRPs | CRP4 and CRP5 |
| Total channels | 6144 |
| Data format | WIBEth |
| Sampling interval | 0.512 µs |
| Channel map | PD2VDTPCChannelMap |

The raw data file is not included in this repository.

To analyse a different file, modify the `filename` variable in the Python scripts.

## 4. DQM Tools

Install the DUNE Data Quality Monitoring tools for independent comparison of channel pedestal and RMS measurements.

```bash
git clone https://github.com/DUNE-DAQ/dqmtools.git
cd dqmtools
python -m pip install -e .
plotly_get_chrome
cd ..
```

Define the input file:

```bash
FILE="/unix/dune/asztuc/data/np02vd_raw_run045097_0013_df-s02-d0_dw_0_20260818T105142.hdf5.copied"
```

Generate the DQM results for the first trigger record:

```bash
dqm_analyzer --vd --nrecords 1 --nworkers 2 "$FILE" > dqm_exercise4_results.txt 2>&1
```

Generate the DQM results for all 19 trigger records:

```bash
dqm_analyzer --vd --nrecords 19 --nworkers 2 "$FILE" > dqm_19_records_results.txt 2>&1
```

## 5. Running the Analysis

### Main Analysis

```bash
python np02_analysis.py
```

The main analysis includes:

- WIBEth frame expansion and ADC validation.
- Electronics-to-offline channel mapping.
- ADC waveform extraction.
- Channel pedestal and RMS calculations.
- Identification of high-RMS and low-RMS channels.
- Comparison with DQM results.
- Collection-plane event displays.
- RMS stability across all 19 trigger records.
- Channel ordering and track continuity investigations.

### Additional Analysis

```bash
python np02_additional_analysis.py
```

The additional analysis includes:

- Conventional RMS and robust noise estimation.
- Persistent low-RMS channel investigations.
- Signal occupancy and local channel response.
- Hardware-level noise clustering.
- Frequency-domain analysis.
- Coherent noise subtraction.
- Signal-to-noise ratio and signal preservation studies.

## 6. Output

The scripts generate plots, numerical summaries and CSV files in the working directory.

Generated plots, raw data and analysis output files are not included in the repository.

## 7. Repository Structure

```text
ProtoDUNE-NP02-Analysis/
├── README.md
├── np02_analysis.py
└── np02_additional_analysis.py
```

## 8. Branches

- `main`: Main analysis code.
- `np02-dev`: Ongoing development and additional investigations.

## 9. References

- [DUNE DAQ Documentation](https://dune-daq-sw.readthedocs.io/)
- [DUNE DAQ GitHub](https://github.com/DUNE-DAQ)
- [DUNE DQM Tools](https://github.com/DUNE-DAQ/dqmtools)
- [DUNE Software](https://github.com/DUNE)
