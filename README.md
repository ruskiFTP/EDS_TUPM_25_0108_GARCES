# Automated Telemetry Analysis of GPU Thermal Throttling

**Author:** Andrian Viajante Garces  
**Section:** BSECE-1A, Technological University of the Philippines Manila  
**Course:** Computer Programming 1 - Engineering Data Systems Pipeline  
**Topic ID:** AIP-02 (GPU Thermal Throttling)  

## Project Overview
This repository contains an automated, object-oriented Python data pipeline designed to ingest, clean, and statistically analyze high-frequency machine telemetry. The primary objective is to evaluate hardware thermal throttling signatures under sustained Proof-of-Work cryptomining workloads.

The pipeline utilizes `pandas` for programmatic data wrangling, `NumPy` for high-performance statistical vectorization, and a comprehensive `Matplotlib`, `Seaborn`, and `Plotly` suite for empirical visualization.

## Directory Structure
To ensure the pipeline executes correctly, the local repository must match the following structure:

```text
Final Proj/
│
├── main.py                     # Primary execution pipeline
├── requirements.txt            # Library dependencies
├── README.md                   # Project documentation
│
├── data/
│   ├── dataset_original.csv    # Raw Kaggle telemetry (BitCoin_Mining.csv)
│   └── dataset_cleaned.csv     # Auto-generated processed output
│
└── outputs/                    # Auto-generated visualizations
    ├── plot_1_temp_histogram.png
    ├── plot_2_throttling_scatter.png
    ├── plot_3_correlation_heatmap.png
    ├── plot_4_dual_axis_timeseries.png
    ├── animated_1_rolling_window.html
    └── animated_2_cumulative_scatter.html