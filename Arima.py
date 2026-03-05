import os
import warnings
import time
import multiprocessing
import platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import yfinance as yf
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from itertools import product
from joblib import Parallel, delayed

from utils import verify_stationarity, set_plot_style

class Arima:
    def __init__(self, p_upper, q_upper, ticker, start_date, end_date):
        self.p_upper = p_upper
        self.q_upper = q_upper
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        
    def prepare_data(self):
        df = yf.download(self.ticker, start=self.start_date, end=self.end_date)
        if df.empty:
            raise ValueError(f"No data found for {self.ticker} between {self.start_date} and {self.end_date}")

        if not isinstance(df.index, pd.DatetimeIndex):
            if "Date" in df.columns:
                df = df.set_index("Date")
            df.index = pd.to_datetime(df.index)

        closing_prices = df["Close"].copy()
        if hasattr(closing_prices, 'squeeze'):
            closing_prices = closing_prices.squeeze()

        if closing_prices.isnull().any():
            warnings.warn(f"Found {closing_prices.isnull().sum()} missing 'Close' values — applying ffill/bfill.")
            closing_prices = closing_prices.ffill().bfill()

        closing_prices = closing_prices.dropna()

        if len(closing_prices) < 10:
            raise ValueError(f"Not enough data points for {self.ticker} after cleaning.")

        split = int(len(closing_prices) * 0.8)
        train, test = closing_prices.iloc[:split], closing_prices.iloc[split:]

        return train, test
    
    def evaluate_arima_order(self, order, data):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                warnings.filterwarnings("ignore", category=UserWarning)
                model = ARIMA(data, order=order)
                model_fit = model.fit()

            return (order, model_fit.aic)
        
        except Exception:
            return (order, float('inf'))
    
    def evaluate_chunk(self, chunk, data):
        results = []
        for order in chunk:
            results.append(self.evaluate_arima_order(order, data))

        return results


    @staticmethod
    def compute_auto_chunk_size(n_tasks, n_jobs=-1, chunks_per_core=2):
        effective_cores = n_jobs if n_jobs > 0 else multiprocessing.cpu_count()

        return max(1, n_tasks // (effective_cores * chunks_per_core))

    def select_best_order(self, train_data, lower_bound=0, upper_bound=0, n_jobs=-1, backend="loky", chunk_size=0):
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        range_p = range(lower_bound, upper_bound + 1)
        range_q = range(lower_bound, upper_bound + 1)
        d = range(0, verify_stationarity(train_data) + 1)
        parameter_grid = list(product(range_p, d, range_q))
        n_tasks = len(parameter_grid)

        if chunk_size <= 0:
            chunk_size = self.compute_auto_chunk_size(n_tasks, n_jobs)

        print(f"Starting grid search with {n_tasks} combinations "
              f"(n_jobs={n_jobs}, chunk_size={chunk_size})...")
        data_arr = np.asarray(train_data)

        if chunk_size <= 1:
            results = Parallel(n_jobs=n_jobs, backend=backend)(
                delayed(self.evaluate_arima_order)(order, data_arr) for order in parameter_grid
            )
        else:
            chunks = [parameter_grid[i:i + chunk_size] for i in range(0, len(parameter_grid), chunk_size)]
            chunk_results = Parallel(n_jobs=n_jobs, backend=backend)(
                delayed(self.evaluate_chunk)(chunk, data_arr) for chunk in chunks
            )
            results = [item for sublist in chunk_results for item in sublist]

        best_result = min(results, key=lambda x: x[1])
        best_order, best_aic = best_result

        return best_order, best_aic

    
    def run_arima_pipeline(self, ticker, start_date, end_date, p_lower=0, p_upper=6, q_lower=0, q_upper=6, n_jobs=-1, show_plot=True, save_path=None, backend="loky", figsize=(7, 5), chunk_size=0, preloaded_data=None):
        if preloaded_data is not None:
            train_series, test_series = preloaded_data
        else:
            train_series, test_series = self.prepare_data()
        
        p_bound = max(p_lower, p_upper)
        q_bound = max(q_lower, q_upper)
        search_bound = max(p_bound, q_bound)
        
        best_order, best_aic = self.select_best_order(train_series, lower_bound=0, upper_bound=search_bound, n_jobs=n_jobs, backend=backend, chunk_size=chunk_size)
        history = np.array(train_series)
        test = np.array(test_series)
        predictions = []

        for i in range(len(test)):
            model = ARIMA(history, order=best_order)
            model_fit = model.fit()
            hat = model_fit.forecast(steps=1)[0]
            predictions.append(hat)
            observed = test[i]
            history = np.concatenate((history, np.array([observed])))

        predictions = np.array(predictions)
        rmse = np.sqrt(np.mean((predictions - test) ** 2))
        mae = np.mean(np.abs(predictions - test))
        mape = np.mean(np.abs((test - predictions) / test)) * 100
        
        preds_series = pd.Series(predictions, index=test_series.index)
        actual_series = test_series
        actual_series.index = pd.to_datetime(actual_series.index)
        preds_series.index = pd.to_datetime(preds_series.index)
        
        last_actual_value = test[-1] if len(test) else None
        last_prediction_value = predictions[-1] if len(predictions) else None
        final_model = ARIMA(history, order=best_order).fit()
        next_prediction_value = final_model.forecast(steps=1)[0]

        if show_plot or save_path:
            self.plot_results(actual_series, preds_series, ticker, save_path, show_plot, figsize)

        return {
            "ticker": ticker,
            "order": best_order,
            "aic": best_aic,
            "rmse": rmse,
            "mae": mae,
            "predictions": predictions,
            "test": test,
            "test_dates": test_series.index.values,
            "mape": mape,
            "last_actual_value": last_actual_value,
            "last_prediction_value": last_prediction_value,
            "next_prediction_value": next_prediction_value,
        }


    def plot_results(self, actual_series, preds_series, ticker, save_path=None, show_plot=True, figsize=(7, 5)):
        set_plot_style()
        plt.figure(figsize=figsize)
        plt.plot(actual_series.index, actual_series.values, label="Actual price", color="green")
        plt.plot(preds_series.index, preds_series.values, label="Predictions", linestyle="--", color="purple")
        
        ax = plt.gca()
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%Y'))
        plt.ylabel(r"Closing price (R\$)")
        plt.xlabel("Date")
        plt.title(f"ARIMA predictions vs. actual price for {ticker}")
        plt.legend(loc="best", edgecolor="black")
        plt.tight_layout()
        plt.xticks(rotation=45, ha="right")

        if save_path:
            save_dir = os.path.dirname(save_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            plt.savefig(save_path, format="png", bbox_inches="tight", dpi=300)
        if show_plot:
            plt.show()
        plt.close()
    

    def print_pipeline_evaluation(self, results):
        ticker = results["ticker"]
        best_order = results["order"]
        best_aic = results["aic"]
        rmse = results["rmse"]
        mae = results["mae"]
        mape = results["mape"]

        print(f"\n--- Execution report for {ticker} ---")
        print(f"Optimized ARIMA order: {best_order} (AIC: {best_aic:.2f})")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE:  {mae:.4f}")
        print(f"MAPE: {mape:.4f}")
        
        last_actual = results.get("last_actual_value")
        last_pred = results.get("last_prediction_value")
        next_pred = results.get("next_prediction_value")
        
        if last_actual is not None:
            print(f"Last actual value: {last_actual:.4f}")
        if last_pred is not None:
            print(f"ARIMA prediction for last point: {last_pred:.4f}")
        if next_pred is not None:
            print(f"ARIMA prediction for next point: {next_pred:.4f}")

        print("\n*** Summary ***")
        print("A low AIC indicates the fitted order was the most appropriate for the tested configuration.")
        print("RMSE and MAE are accuracy metrics — the lower, the more precise the model.")
        print("MAPE represents the average percentage error relative to the actual values.")
    

    def run_speed_test_span(self, chunk_size=0, show_plot=False, save_path=None, run_serial=False):
        print("#" * 66)
        print("Platform:", platform.platform())
        print("Logical CPU cores:", multiprocessing.cpu_count())
        print(f"Date range: {self.start_date} -> {self.end_date}")
        print(f"Chunk size: {'auto' if chunk_size <= 0 else chunk_size}")
        print("#" * 66)

        P_UPPER = self.p_upper
        Q_UPPER = self.q_upper
        time_serial = None

        if run_serial:
            print("--- Starting Serial Test (n_jobs=1) ---")
            start_time_serial = time.perf_counter()
            serial_image_path = f"images/{self.ticker}_serial.png" if not save_path else None
            serial_results = self.run_arima_pipeline(
                self.ticker, self.start_date, self.end_date,
                p_lower=0, p_upper=P_UPPER,
                q_lower=0, q_upper=Q_UPPER,
                show_plot=False,
                save_path=serial_image_path,
                n_jobs=1,
                backend="loky",
                chunk_size=1
            )
            end_time_serial = time.perf_counter()
            time_serial = end_time_serial - start_time_serial
            print(f"--- Serial Test Complete: {time_serial:.4f} seconds ---")
            self.print_pipeline_evaluation(serial_results)
            print("-" * 82)

        print("\n--- Starting Parallel Execution ---")
        start_time_parallel = time.perf_counter()
        if not save_path:
            save_path = f"images/{self.ticker}_parallel.png"
        parallel_results = self.run_arima_pipeline(
            self.ticker, self.start_date, self.end_date,
            p_lower=0, p_upper=P_UPPER,
            q_lower=0, q_upper=Q_UPPER,
            show_plot=show_plot,
            save_path=save_path,
            n_jobs=-1,
            backend="loky",
            chunk_size=chunk_size
        )
        end_time_parallel = time.perf_counter()
        time_parallel = end_time_parallel - start_time_parallel
        print(f"--- Parallel Execution Complete: {time_parallel:.4f} seconds ---")
        self.print_pipeline_evaluation(parallel_results)
        print("-" * 82)

        if run_serial and time_serial:
            speedup = time_serial / time_parallel if time_parallel > 0 else float('inf')
            print("\n--- Speedup Report ---")
            print(f"Serial time (1 core):       {time_serial:.4f}s")
            print(f"Parallel time (all cores):  {time_parallel:.4f}s")
            print(f"Speedup:                    {speedup:.2f}x")
            print(f"(Parallel processing was {speedup:.2f}x faster)")
        print("#" * 66)
        print()


