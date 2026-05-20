# ARIMA Pipeline with Parallel Grid Search

An automated pipeline for financial time series forecasting using ARIMA, with parallelized parameter search.

## Overview

The pipeline performs a grid search over ARIMA *(p, d, q)* orders, evaluating each candidate in parallel. The order that minimizes the AIC (Akaike Information Criterion) is selected for forecasting.

## Installation

### Using a virtual environment

```bash
python -m venv venv
source venv/bin/activate    # linux/macOS
venv\Scripts\activate       # windows

pip install -r requirements.txt
```

### Without a virtual environment

```bash
pip install -r requirements.txt
```

## Usage

Run with the default preset:

```bash
python main.py
```

Select a different preset:

```bash
python main.py --preset medium
```

Override parameters directly:

```bash
python main.py --ticker ITUB4.SA --start-date 2023-01-01 --end-date 2024-01-01 --p-upper 4 --q-upper 4 --chunk-size auto
```

Low values for *p* and *q* are recommended given the nature of the model.

### Options

| Flag | Description |
|------|-------------|
| `--ticker` | Yahoo Finance ticker symbol |
| `--start-date`, `--end-date` | Analysis period (YYYY-MM-DD) |
| `--p-upper`, `--q-upper` | Upper bounds for *p* and *q* in the grid search |
| `--chunk-size` | Number of orders grouped per parallel job (use `auto` for automatic) |
| `--no-capture` | Print output to the console only |
| `--no-log` | Do not write output to a log file |
| `--log-file` | Custom path for the log file |
| `--show-plot` | Display the actual vs. predicted price chart |
| `--save-image PATH` | Save the chart as PNG to the given path |
| `--run-serial` | Run serial test for performance comparison (disabled by default) |

### Output

By default, the pipeline runs only the parallel version for faster execution. Results are saved to:
- Log file: `{ticker}.txt` (unless `--no-log` is specified)
- Chart image: `images/{ticker}_parallel.png` (unless `--save-image` is specified)

Use `--run-serial` to compare parallel vs. serial execution and generate a speedup report.

## Paper
A preprint is available [here](https://zenodo.org/records/19011374).

