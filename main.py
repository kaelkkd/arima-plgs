import argparse
import contextlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from Arima import Arima

TEST_PRESETS = {
    "small": {
        "ticker": "PETR4.SA",
        "start_date": "2024-12-16",
        "end_date": "2025-06-16",
        "p_upper": 5,
        "q_upper": 5,
        "chunk_size": 10,
    },
    "medium": {
        "ticker": "PETR4.SA",
        "start_date": "2022-06-16",
        "end_date": "2025-06-16",
        "p_upper": 5,
        "q_upper": 5,
        "chunk_size": 10,
    },
    "long": {
        "ticker": "PETR4.SA",
        "start_date": "2017-06-16",
        "end_date": "2025-06-17",
        "p_upper": 5,
        "q_upper": 5,
        "chunk_size": 10,
    },
}


@dataclass
class TestParams:
    ticker: str
    start_date: str
    end_date: str
    p_upper: int
    q_upper: int
    chunk_size: int
    log_file: Optional[str]
    capture_output: bool
    show_plot: bool
    save_image: Optional[str]
    run_serial: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ARIMA pipeline with customizable parameters.")
    parser.add_argument("--preset", choices=TEST_PRESETS.keys(), default="small", help="Load a parameter preset.")
    parser.add_argument("--ticker", help="Yahoo Finance ticker symbol.")
    parser.add_argument("--start-date", help="Start date for the time series (YYYY-MM-DD).")
    parser.add_argument("--end-date", help="End date for the time series (YYYY-MM-DD).")
    parser.add_argument("--p-upper", type=int, help="Upper bound for p in ARIMA(p,d,q).")
    parser.add_argument("--q-upper", type=int, help="Upper bound for q in ARIMA(p,d,q).")
    parser.add_argument("--chunk-size", help="Chunk size for the parallel grid search (use 'auto' for automatic, or an integer).")
    parser.add_argument("--log-file", help="Path to save captured output logs.")
    parser.add_argument("--no-log", action="store_true", help="Do not save execution logs.")
    parser.add_argument("--no-capture", action="store_true", help="Print output to console without saving.")
    parser.add_argument("--show-plot", action="store_true", help="Display the plot after execution.")
    parser.add_argument("--save-image", help="File path to save the generated figure (e.g. images/plot.png).")
    parser.add_argument("--run-serial", action="store_true", help="Run serial test for performance comparison (disabled by default).")
    
    return parser.parse_args()

def build_params(args: argparse.Namespace):
    preset = TEST_PRESETS[args.preset]

    def value(key):
        return getattr(args, key, None) if getattr(args, key, None) is not None else preset[key]

    ticker = value("ticker")
    log_file = None if args.no_log else (args.log_file or f"{ticker}.txt")
    
    chunk_size = value("chunk_size")
    if isinstance(chunk_size, str) and chunk_size.lower() == 'auto':
        chunk_size = 0
    elif isinstance(chunk_size, str):
        chunk_size = int(chunk_size)

    return TestParams(
        ticker=ticker,
        start_date=value("start_date"),
        end_date=value("end_date"),
        p_upper=value("p_upper"),
        q_upper=value("q_upper"),
        chunk_size=chunk_size,
        log_file=log_file,
        capture_output=not args.no_capture,
        show_plot=args.show_plot,
        save_image=args.save_image,
        run_serial=args.run_serial,
    )


def run_test(params: TestParams):
    runner = Arima(
        ticker=params.ticker,
        start_date=params.start_date,
        end_date=params.end_date,
        p_upper=params.p_upper,
        q_upper=params.q_upper,
    )

    print(f"Starting tests for {params.ticker}")
    buffer = io.StringIO()
    with contextlib.ExitStack() as stack:
        if params.capture_output:
            stack.enter_context(contextlib.redirect_stdout(buffer))
            stack.enter_context(contextlib.redirect_stderr(buffer))
        runner.run_speed_test_span(
            chunk_size=params.chunk_size,
            show_plot=params.show_plot,
            save_path=params.save_image,
            run_serial=params.run_serial,
        )

    if params.capture_output and params.log_file:
        Path(params.log_file).write_text(buffer.getvalue(), encoding="utf-8")
        print(f"Saved all terminal output to '{params.log_file}'.")


if __name__ == "__main__":
    cli_args = parse_args()
    test_params = build_params(cli_args)
    run_test(test_params)