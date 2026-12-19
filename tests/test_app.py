import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from app import create_app


class IncrementModel:
    feature_names_in_ = ["temperature", "wind", "doy_sin", "doy_cos"]
    n_features_in_ = 4

    def __init__(self, feature: str, increment: float) -> None:
        self.feature = feature
        self.increment = increment
        self.inputs: list[dict[str, float]] = []

    def predict(self, values: pd.DataFrame) -> np.ndarray:
        row = values.iloc[0].to_dict()
        self.inputs.append(row)
        return np.array([row[self.feature] + self.increment])


class WeatherAppTests(unittest.TestCase):
    def _write_history(self, directory: str) -> Path:
        path = Path(directory) / "cleaned_data.csv"
        path.write_text(
            "time,temperature,wind\n2026-12-07,10,2\n",
            encoding="utf-8",
        )
        return path

    def _models(self) -> tuple[dict[str, IncrementModel], IncrementModel]:
        temperature = IncrementModel("temperature", 1)
        wind = IncrementModel("wind", 0.5)
        return {"temperature": temperature, "wind": wind}, temperature

    def test_selected_date_gets_seven_recursive_daily_forecasts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_path = self._write_history(directory)
            models, temperature_model = self._models()
            app = create_app(model=models, data_path=data_path)
            app.config["TESTING"] = True

            response = app.test_client().post(
                "/", data={"start_date": "2026-12-10"}
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data.count(b'class="forecast-card"'), 7)
        self.assertIn(b"10 December 2026", response.data)
        self.assertIn(b"16 December 2026", response.data)
        self.assertNotIn(b"08 December 2026", response.data)
        self.assertIn(b"19.00", response.data)
        self.assertIn(b"5.00", response.data)

        self.assertEqual(len(temperature_model.inputs), 9)
        first_input = temperature_model.inputs[0]
        self.assertEqual(first_input["temperature"], 10)
        expected_angle = 2 * math.pi * 342 / 365.25
        self.assertAlmostEqual(first_input["doy_sin"], math.sin(expected_angle))
        self.assertAlmostEqual(first_input["doy_cos"], math.cos(expected_angle))
        self.assertEqual(temperature_model.inputs[2]["temperature"], 12)

    def test_start_date_must_be_after_latest_dataset_date(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            app = create_app(
                model=self._models()[0],
                data_path=self._write_history(directory),
            )
            app.config["TESTING"] = True

            response = app.test_client().post(
                "/", data={"start_date": "2026-12-07"}
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Choose a start date after the latest dataset date", response.data)

    def test_missing_dataset_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing_path = Path(directory) / "missing.csv"
            app = create_app(model=self._models()[0], data_path=missing_path)
            app.config["TESTING"] = True

            response = app.test_client().get("/")

        self.assertEqual(response.status_code, 503)
        self.assertIn(b"Weather dataset not found", response.data)


if __name__ == "__main__":
    unittest.main()
