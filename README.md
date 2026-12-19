# Weather prediction Flask app

This app loads `weathermodels.pkl` from `C:\Users\PC\Desktop\weathermodels.pkl`
and seeds forecasts from `cleaned_data.csv` on the Desktop by default. Enter
only a start date; the app takes the latest complete weather row, builds
day-of-year sine/cosine features, rolls each day's model predictions into the
next day, and displays seven consecutive forecasts beginning on the selected
date. If the selected date is later than the latest dataset date, the app
recursively advances through the intervening days before showing the requested
week.

## Run on Windows

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000> in a browser. To use files at other locations,
set `WEATHER_MODEL_PATH` and/or `WEATHER_DATA_PATH` before starting the app:

```powershell
$env:WEATHER_MODEL_PATH = 'C:\path\to\weathermodels.pkl'
$env:WEATHER_DATA_PATH = 'C:\path\to\cleaned_data.csv'
python app.py
```

The health endpoint is available at <http://127.0.0.1:5000/health>. Keep the app
bound to localhost unless you add appropriate authentication and network
protections.

## Model file safety and compatibility

Only load a `.pkl`/joblib file you trust: deserializing it can execute code.
The model's LightGBM, scikit-learn, and other dependency versions may also need
to match the environment in which it was saved. If loading fails, the app logs
the cause and displays an actionable error instead of silently returning a
prediction.

The seasonal inputs use `sin(2*pi*day_of_year/365.25)` and
`cos(2*pi*day_of_year/365.25)`. This should match the preprocessing used when
training the saved model; change the divisor if the training pipeline used a
different convention.
