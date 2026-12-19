import math
import os
import re
from collections.abc import Mapping
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request


DEFAULT_MODEL_PATH = Path(r"C:\Users\PC\Desktop\weathermodels.pkl")
DEFAULT_DATA_PATH = Path(r"C:\Users\PC\Desktop\cleaned_data.csv")
DEFAULT_FEATURE_NAMES = [
    "temperature_2m_max_(°C)",
    "temperature_2m_min_(°C)",
    "temperature_2m_mean_(°C)",
    "precipitation_sum_(mm)",
    "snowfall_sum_(cm)",
    "wind_speed_10m_max_(km/h)",
    "doy_sin",
    "doy_cos",
]
DATE_FEATURES = {"doy_sin", "doy_cos"}
_MODEL_NOT_PROVIDED = object()


def _normalise_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")


def _model_entries(model: Any) -> list[tuple[str, Any]]:
    if isinstance(model, Mapping):
        entries = [
            (str(name), estimator)
            for name, estimator in model.items()
            if callable(getattr(estimator, "predict", None))
        ]
    elif callable(getattr(model, "predict", None)):
        entries = [(type(model).__name__, model)]
    else:
        entries = []

    if not entries:
        raise ValueError("The loaded file does not contain any predictive models.")
    return entries


def _estimator_feature_names(estimator: Any) -> list[str] | None:
    for attribute in ("feature_names_in_", "feature_name_"):
        names = getattr(estimator, attribute, None)
        if names is not None:
            result = [str(name) for name in names]
            if result:
                return result

    booster = getattr(estimator, "booster_", None)
    if booster is None:
        booster = getattr(estimator, "_Booster", None)
    get_names = getattr(booster, "feature_name", None)
    if callable(get_names):
        names = get_names()
        if names:
            return [str(name) for name in names]
    return None


def _estimator_feature_count(estimator: Any) -> int | None:
    count = getattr(estimator, "n_features_in_", None)
    if count is not None:
        return int(count)

    booster = getattr(estimator, "booster_", None)
    if booster is None:
        booster = getattr(estimator, "_Booster", None)
    get_count = getattr(booster, "num_feature", None)
    if callable(get_count):
        return int(get_count())
    return None


def _feature_schema(entries: list[tuple[str, Any]]) -> tuple[list[str], bool]:
    names: list[str] | None = None
    expected_count: int | None = None

    for label, estimator in entries:
        current_names = _estimator_feature_names(estimator)
        current_count = _estimator_feature_count(estimator)
        if current_names is not None:
            if names is not None and current_names != names:
                raise ValueError(
                    f"Model '{label}' uses a different feature order from the other models."
                )
            names = current_names
        if current_count is not None:
            if expected_count is not None and current_count != expected_count:
                raise ValueError(
                    f"Model '{label}' expects {current_count} features, "
                    f"but the other models expect {expected_count}."
                )
            expected_count = current_count

    if names is not None:
        if expected_count is not None and len(names) != expected_count:
            raise ValueError("The model's feature names and feature count do not match.")
        return names, True

    if expected_count != len(DEFAULT_FEATURE_NAMES):
        raise ValueError(
            "The model does not expose feature names and does not have the "
            "expected eight weather inputs."
        )
    return DEFAULT_FEATURE_NAMES, False


def _target_features(
    entries: list[tuple[str, Any]], feature_names: list[str]
) -> list[tuple[str, str]]:
    weather_features = {
        _normalise_name(name): name
        for name in feature_names
        if _normalise_name(name) not in DATE_FEATURES
    }
    targets = []
    for label, _ in entries:
        feature_key = _normalise_name(label)
        if feature_key not in weather_features:
            raise ValueError(
                f"Model output '{label}' does not match an input weather feature, "
                "so its prediction cannot be rolled into the next day."
            )
        targets.append((label, feature_key))
    return targets


def _load_latest_history(
    data_path: Path, feature_names: list[str]
) -> tuple[date, dict[str, float]]:
    if not data_path.is_file():
        raise FileNotFoundError(f"Weather dataset not found: {data_path}")

    history = pd.read_csv(data_path, encoding="utf-8-sig")
    if history.empty:
        raise ValueError("The weather dataset has no rows.")

    columns_by_name: dict[str, str] = {}
    for column in history.columns:
        key = _normalise_name(str(column))
        if key in columns_by_name:
            raise ValueError(f"Dataset has ambiguous columns matching '{column}'.")
        columns_by_name[key] = str(column)

    date_column = columns_by_name.get("time")
    if date_column is None:
        raise ValueError("The weather dataset must contain a 'time' date column.")

    required_features = [
        name for name in feature_names if _normalise_name(name) not in DATE_FEATURES
    ]
    source_columns: dict[str, str] = {}
    for feature in required_features:
        key = _normalise_name(feature)
        source_column = columns_by_name.get(key)
        if source_column is None:
            raise ValueError(
                f"Dataset is missing the model input column for '{feature}'."
            )
        source_columns[key] = source_column

    history["_parsed_date"] = pd.to_datetime(history[date_column], errors="coerce")
    numeric_columns = list(source_columns.values())
    for column in numeric_columns:
        history[column] = pd.to_numeric(history[column], errors="coerce")
    history = history.dropna(subset=["_parsed_date", *numeric_columns])
    if history.empty:
        raise ValueError("The dataset has no complete, valid weather rows.")

    history = history.sort_values("_parsed_date")
    latest = history.iloc[-1]
    latest_date = latest["_parsed_date"].date()
    latest_values = {
        key: float(latest[column]) for key, column in source_columns.items()
    }
    return latest_date, latest_values


def _predict_value(estimator: Any, model_input: Any, label: str) -> float:
    values = np.asarray(estimator.predict(model_input)).reshape(-1)
    if values.size != 1:
        raise ValueError(
            f"Model '{label}' returned {values.size} values; expected one."
        )
    value = float(values[0])
    if not math.isfinite(value):
        raise ValueError(f"Model '{label}' returned a non-finite prediction.")
    return value


def _metric_value(values: dict[str, float], *fragments: str) -> float | None:
    for key, value in values.items():
        if all(fragment in key for fragment in fragments):
            return value
    return None


def _classify_weather(
    precip: float | None, snow: float | None, wind: float | None
) -> tuple[str, str]:
    safe_precip = max(0.0, precip or 0.0)
    safe_snow = max(0.0, snow or 0.0)
    safe_wind = max(0.0, wind or 0.0)

    if safe_snow >= 0.5:
        return "Snowfall", "snow"
    if safe_precip >= 8.0:
        return "Heavy Rain", "rain"
    if safe_precip >= 1.5:
        return "Light Showers", "showers"
    if safe_wind >= 25.0:
        return "Windy", "wind"
    if safe_precip >= 0.3 or safe_snow >= 0.1:
        return "Overcast", "cloudy"
    if safe_wind >= 12.0:
        return "Partly Cloudy", "partly-cloudy"
    return "Sunny", "sunny"


def _build_forecast_summary(forecasts: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not forecasts:
        return None

    has_weather_temps = any(
        day["temp_max"] is not None or day["temp_min"] is not None
        for day in forecasts
    )
    if not has_weather_temps:
        return None

    mean_candidates = [
        day["temp_mean"]
        if day["temp_mean"] is not None
        else (
            (day["temp_max"] + day["temp_min"]) / 2.0
            if day["temp_max"] is not None and day["temp_min"] is not None
            else (day["temp_max"] if day["temp_max"] is not None else day["temp_min"])
        )
        for day in forecasts
    ]
    valid_means = [v for v in mean_candidates if v is not None]
    valid_max = [day["temp_max"] for day in forecasts if day["temp_max"] is not None]
    valid_min = [day["temp_min"] for day in forecasts if day["temp_min"] is not None]
    total_precip = sum(max(0.0, day["precipitation"] or 0.0) for day in forecasts)
    total_snow = sum(max(0.0, day["snowfall"] or 0.0) for day in forecasts)

    if total_precip >= 15.0 or total_snow >= 5.0:
        outlook = "High"
        outlook_class = "high"
    elif total_precip >= 4.0 or total_snow >= 1.0:
        outlook = "Moderate"
        outlook_class = "moderate"
    else:
        outlook = "Low"
        outlook_class = "low"

    return {
        "avg_temp": round(sum(valid_means) / len(valid_means), 1) if valid_means else None,
        "max_temp": round(max(valid_max)) if valid_max else None,
        "min_temp": round(min(valid_min)) if valid_min else None,
        "total_precip": round(total_precip, 1),
        "total_snow": round(total_snow, 1),
        "outlook": outlook,
        "outlook_class": outlook_class,
        "chart": {
            "labels": [day["axis_date"] for day in forecasts],
            "full_dates": [day["date"] for day in forecasts],
            "max_temps": [
                round(day["temp_max"], 1) if day["temp_max"] is not None else None
                for day in forecasts
            ],
            "min_temps": [
                round(day["temp_min"], 1) if day["temp_min"] is not None else None
                for day in forecasts
            ],
            "conditions": [day["condition"] for day in forecasts],
        },
    }


def _forecast_seven_days(
    entries: list[tuple[str, Any]],
    targets: list[tuple[str, str]],
    feature_names: list[str],
    has_feature_names: bool,
    history_date: date,
    latest_values: dict[str, float],
    start_date: date,
) -> list[dict[str, Any]]:
    if start_date <= history_date:
        raise ValueError(
            f"Choose a start date after the latest dataset date "
            f"({history_date.strftime('%d %B %Y')})."
        )

    end_date = start_date + timedelta(days=6)
    forecast_date = history_date + timedelta(days=1)
    rolling_values = latest_values.copy()
    forecasts = []

    while forecast_date <= end_date:
        day_of_year = forecast_date.timetuple().tm_yday
        angle = 2 * math.pi * day_of_year / 365.25
        values_by_name = rolling_values.copy()
        values_by_name["doy_sin"] = math.sin(angle)
        values_by_name["doy_cos"] = math.cos(angle)

        try:
            ordered_values = [
                values_by_name[_normalise_name(feature)]
                for feature in feature_names
            ]
        except KeyError as exc:
            raise ValueError(
                f"Could not generate model input for feature '{exc.args[0]}'."
            ) from exc

        if has_feature_names:
            model_input = pd.DataFrame([ordered_values], columns=feature_names)
        else:
            model_input = np.asarray(ordered_values, dtype=float).reshape(1, -1)

        daily_predictions = []
        predicted_map: dict[str, float] = {}
        next_values = rolling_values.copy()
        for (label, estimator), (_, target_key) in zip(entries, targets):
            prediction = _predict_value(estimator, model_input, label)
            next_values[target_key] = prediction
            predicted_map[target_key] = prediction
            daily_predictions.append(
                {"name": label, "value": f"{prediction:.2f}"}
            )

        rolling_values = next_values
        if forecast_date >= start_date:
            temp_max = _metric_value(predicted_map, "temperature", "max")
            temp_min = _metric_value(predicted_map, "temperature", "min")
            temp_mean = _metric_value(predicted_map, "temperature", "mean")
            precipitation = _metric_value(predicted_map, "precipitation")
            snowfall = _metric_value(predicted_map, "snowfall")
            wind_speed = _metric_value(predicted_map, "wind")
            condition, icon = _classify_weather(precipitation, snowfall, wind_speed)
            has_structured = temp_max is not None and temp_min is not None

            forecasts.append(
                {
                    "day_number": len(forecasts) + 1,
                    "date": forecast_date.strftime("%d %B %Y"),
                    "short_date": forecast_date.strftime("%a %d %b"),
                    "axis_date": forecast_date.strftime("%a %d"),
                    "predictions": daily_predictions,
                    "has_structured": has_structured,
                    "temp_max": temp_max,
                    "temp_min": temp_min,
                    "temp_mean": temp_mean,
                    "display_max_int": int(round(temp_max)) if temp_max is not None else None,
                    "display_min_int": int(round(temp_min)) if temp_min is not None else None,
                    "precipitation": precipitation,
                    "snowfall": snowfall,
                    "wind_speed": wind_speed,
                    "display_precip": max(0.0, precipitation) if precipitation is not None else None,
                    "display_snow": max(0.0, snowfall) if snowfall is not None else None,
                    "display_wind": max(0.0, wind_speed) if wind_speed is not None else None,
                    "condition": condition,
                    "icon": icon,
                }
            )
        forecast_date += timedelta(days=1)

    if len(forecasts) != 7:
        raise RuntimeError(f"Expected 7 forecast days, generated {len(forecasts)}.")
    return forecasts


def create_app(
    model_path: str | Path | None = None,
    model: Any = _MODEL_NOT_PROVIDED,
    data_path: str | Path | None = None,
) -> Flask:
    app = Flask(__name__)
    configured_model_path = model_path or os.environ.get(
        "WEATHER_MODEL_PATH", str(DEFAULT_MODEL_PATH)
    )
    configured_data_path = data_path or os.environ.get(
        "WEATHER_DATA_PATH", str(DEFAULT_DATA_PATH)
    )
    model_file = Path(configured_model_path).expanduser()
    data_file = Path(configured_data_path).expanduser()
    app.config["MODEL_PATH"] = model_file
    app.config["DATA_PATH"] = data_file

    state: dict[str, Any] = {
        "prepared": False,
        "model": None if model is _MODEL_NOT_PROVIDED else model,
        "error": None,
    }
    app.extensions["weather_model_state"] = state

    @app.before_request
    def prepare_forecast() -> None:
        if state["prepared"]:
            return
        state["prepared"] = True
        try:
            if model is _MODEL_NOT_PROVIDED:
                if not model_file.is_file():
                    raise FileNotFoundError(f"Model file not found: {model_file}")
                state["model"] = joblib.load(model_file)

            entries = _model_entries(state["model"])
            feature_names, has_feature_names = _feature_schema(entries)
            targets = _target_features(entries, feature_names)
            history_date, latest_values = _load_latest_history(
                data_file, feature_names
            )
            state.update(
                entries=entries,
                feature_names=feature_names,
                has_feature_names=has_feature_names,
                targets=targets,
                history_date=history_date,
                latest_values=latest_values,
            )
        except Exception as exc:
            state["error"] = str(exc)
            app.logger.exception(
                "Could not prepare forecast using model %s and data %s",
                model_file,
                data_file,
            )

    @app.get("/health")
    def health() -> tuple[Any, int]:
        if state["error"] or state["model"] is None:
            return jsonify(status="unavailable", error=state["error"]), 503
        return (
            jsonify(
                status="ready",
                model_file=model_file.name,
                data_file=data_file.name,
                latest_data_date=state["history_date"].isoformat(),
            ),
            200,
        )

    @app.route("/", methods=["GET", "POST"])
    def index() -> tuple[str, int]:
        start_date_value = ""
        forecasts: list[dict[str, Any]] = []
        summary: dict[str, Any] | None = None
        error = state["error"]
        status_code = 503 if error or state["model"] is None else 200
        min_start_date = ""

        if status_code == 200 and state.get("history_date"):
            default_start = state["history_date"] + timedelta(days=1)
            min_start_date = default_start.isoformat()

            if request.method == "POST":
                start_date_value = request.form.get("start_date", "").strip()
                try:
                    start_date = datetime.strptime(
                        start_date_value, "%Y-%m-%d"
                    ).date()
                    forecasts = _forecast_seven_days(
                        state["entries"],
                        state["targets"],
                        state["feature_names"],
                        state["has_feature_names"],
                        state["history_date"],
                        state["latest_values"],
                        start_date,
                    )
                    summary = _build_forecast_summary(forecasts)
                except ValueError as exc:
                    error = str(exc)
                    status_code = 400
                except Exception as exc:
                    app.logger.exception("Seven-day weather forecast failed")
                    error = f"Forecast failed: {exc}"
                    status_code = 500
            else:
                start_date_value = min_start_date
                try:
                    forecasts = _forecast_seven_days(
                        state["entries"],
                        state["targets"],
                        state["feature_names"],
                        state["has_feature_names"],
                        state["history_date"],
                        state["latest_values"],
                        default_start,
                    )
                    summary = _build_forecast_summary(forecasts)
                except Exception as exc:
                    app.logger.exception("Default seven-day weather forecast failed")
                    error = f"Forecast failed: {exc}"
                    status_code = 500

        return render_template(
            "index.html",
            error=error,
            forecasts=forecasts,
            summary=summary,
            start_date_value=start_date_value,
            min_start_date=min_start_date,
            model_file=model_file.name,
            data_file=data_file.name,
            latest_data_date=(
                state["history_date"].strftime("%d %B %Y")
                if state.get("history_date")
                else None
            ),
            ready=status_code != 503,
        ), status_code

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=False,
    )
