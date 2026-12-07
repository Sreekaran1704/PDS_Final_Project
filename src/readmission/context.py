"""Context around a discharge: public holidays, weather and air quality.

Two uses, kept strictly apart:

1. **Live follow-up planning (real data).** For a patient discharged today, look up the
   holidays, weather forecast and PM2.5 forecast inside their follow-up window. These feed the
   hospital rules (HP-09 to HP-11) that adjust *when and how* follow-up happens. They do not
   change the risk prediction.

2. **Simulation (not real data).** The dataset has no dates, so date-based context can't be
   tested as a risk feature. `simulate_discharge_dates` invents dates purely to show what such a
   test looks like. Results from simulated dates must never be reported as findings.

Weather and air quality come from the free Open-Meteo APIs (no key). Only coordinates and dates
are sent; no patient data leaves the machine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import requests

KANSAS_CITY = (39.0997, -94.5786)  # default location, as in the original project

# HP-01: follow-up window in days after discharge, by risk tier
FOLLOW_UP_WINDOW = {"High": (2, 5), "Medium": (7, 14), "Low": (14, 30)}

# HP-10 / HP-11 thresholds
HEAVY_RAIN_MM = 20.0
HEAVY_SNOW_CM = 5.0
EXTREME_HEAT_C = 35.0
EXTREME_COLD_C = -15.0
PM25_LIMIT = 35.0  # µg/m³, EPA "Unhealthy for Sensitive Groups" starts above 35.4

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


@dataclass
class DischargeContext:
    tier: str
    discharge_date: date
    window_start: date
    window_end: date
    holidays: list[tuple[date, str]] = field(default_factory=list)
    weather_alerts: list[str] = field(default_factory=list)
    air_quality_alerts: list[str] = field(default_factory=list)
    data_note: str = ""

    def as_facts(self) -> list[str]:
        facts = [f"Follow-up window for {self.tier} tier: {self.window_start:%a %d %b %Y} "
                 f"to {self.window_end:%a %d %b %Y} (hospital rule HP-01)."]
        if self.holidays:
            names = ", ".join(f"{name} ({d:%d %b})" for d, name in self.holidays)
            facts.append(f"Public holiday(s) inside the follow-up window: {names}.")
        else:
            facts.append("No public holidays inside the follow-up window.")
        facts += self.weather_alerts or ["No severe weather forecast inside the follow-up window."]
        facts += self.air_quality_alerts or ["No poor air quality (PM2.5 > 35 µg/m³) forecast."]
        if self.data_note:
            facts.append(self.data_note)
        return facts


def follow_up_window(tier: str, discharge_date: date) -> tuple[date, date]:
    lo, hi = FOLLOW_UP_WINDOW[tier]
    return discharge_date + timedelta(days=lo), discharge_date + timedelta(days=hi)


def holidays_between(start: date, end: date, country: str = "US") -> list[tuple[date, str]]:
    cal = holidays.country_holidays(country, years=range(start.year, end.year + 1))
    return sorted((d, name) for d, name in cal.items() if start <= d <= end)


def fetch_forecast(lat: float, lon: float, start: date, end: date, timeout: float = 15) -> pd.DataFrame:
    """Daily weather forecast plus daily mean PM2.5. Open-Meteo forecasts about 16 days of
    weather and about 5 days of air quality, so later days come back without values."""
    weather = requests.get(FORECAST_URL, timeout=timeout, params={
        "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 16,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,snowfall_sum",
    })
    weather.raise_for_status()
    daily = pd.DataFrame(weather.json()["daily"]).rename(columns={"time": "date"})
    daily["date"] = pd.to_datetime(daily["date"]).dt.date

    air = requests.get(AIR_QUALITY_URL, timeout=timeout, params={
        "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 7, "hourly": "pm2_5",
    })
    air.raise_for_status()
    hourly = pd.DataFrame(air.json()["hourly"])
    hourly["date"] = pd.to_datetime(hourly["time"]).dt.date
    pm = hourly.groupby("date")["pm2_5"].mean().rename("pm25_mean").reset_index()

    out = daily.merge(pm, on="date", how="left")
    return out[(out["date"] >= start) & (out["date"] <= end)].reset_index(drop=True)


def _alerts(forecast: pd.DataFrame) -> tuple[list[str], list[str]]:
    weather, air = [], []
    for _, row in forecast.iterrows():
        day = f"{row['date']:%a %d %b}"
        if row.get("precipitation_sum", 0) and row["precipitation_sum"] >= HEAVY_RAIN_MM:
            weather.append(f"Heavy precipitation forecast on {day} ({row['precipitation_sum']:.0f} mm).")
        if row.get("snowfall_sum", 0) and row["snowfall_sum"] >= HEAVY_SNOW_CM:
            weather.append(f"Heavy snow forecast on {day} ({row['snowfall_sum']:.0f} cm).")
        if pd.notna(row.get("temperature_2m_max")) and row["temperature_2m_max"] >= EXTREME_HEAT_C:
            weather.append(f"Extreme heat forecast on {day} (max {row['temperature_2m_max']:.0f} °C).")
        if pd.notna(row.get("temperature_2m_min")) and row["temperature_2m_min"] <= EXTREME_COLD_C:
            weather.append(f"Extreme cold forecast on {day} (min {row['temperature_2m_min']:.0f} °C).")
        if pd.notna(row.get("pm25_mean")) and row["pm25_mean"] > PM25_LIMIT:
            air.append(f"PM2.5 forecast above 35 µg/m³ on {day} ({row['pm25_mean']:.0f} µg/m³).")
    return weather, air


def build_context(tier: str, discharge_date: date | None = None, location=KANSAS_CITY,
                  fetch: bool = True) -> DischargeContext:
    discharge_date = discharge_date or date.today()
    start, end = follow_up_window(tier, discharge_date)
    ctx = DischargeContext(tier, discharge_date, start, end, holidays_between(start, end))
    if not fetch:
        ctx.data_note = "Weather and air-quality forecasts were not requested."
        return ctx
    try:
        forecast = fetch_forecast(*location, start, end)
    except (requests.RequestException, KeyError, ValueError) as err:
        ctx.data_note = f"Weather and air-quality forecasts unavailable ({type(err).__name__})."
        return ctx
    ctx.weather_alerts, ctx.air_quality_alerts = _alerts(forecast)
    covered = forecast.dropna(subset=["temperature_2m_max"])
    if len(covered) < (end - start).days + 1:
        last = f"{covered['date'].max():%d %b}" if len(covered) else "none"
        ctx.data_note = (f"Weather forecast covers the window only up to {last}; "
                         "later days should be re-checked closer to the date.")
    return ctx


# ---------------------------------------------------------------- simulation only

def simulate_discharge_dates(cohort: pd.DataFrame, start="2015-01-01", end="2024-12-31") -> pd.Series:
    """SIMULATED dates. encounter_id increases over time, so encounters are spread evenly between
    `start` and `end` in encounter_id order. The real dates are unknown (the data is from 1999-2008);
    these exist only to demonstrate the method."""
    order = cohort["encounter_id"].rank(method="first").to_numpy() - 1
    span = (pd.Timestamp(end) - pd.Timestamp(start)).days
    days = np.floor(order / max(len(cohort) - 1, 1) * span).astype(int)
    return pd.Series(pd.Timestamp(start) + pd.to_timedelta(days, unit="D"), index=cohort.index,
                     name="simulated_discharge_date")


def historical_weather(lat: float, lon: float, start: str, end: str, cache: Path) -> pd.DataFrame:
    """Real daily weather from the Open-Meteo archive, cached to CSV after the first download."""
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["date"])
    resp = requests.get(ARCHIVE_URL, timeout=60, params={
        "latitude": lat, "longitude": lon, "start_date": start, "end_date": end, "timezone": "auto",
        "daily": "temperature_2m_mean,precipitation_sum,snowfall_sum",
    })
    resp.raise_for_status()
    df = pd.DataFrame(resp.json()["daily"]).rename(columns={"time": "date"})
    df["date"] = pd.to_datetime(df["date"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def simulated_context_features(dates: pd.Series, weather: pd.DataFrame) -> pd.DataFrame:
    """Date-based features for the simulation: season, weekday, a holiday within 7 days after
    discharge, and the real weather on the (simulated) discharge day."""
    years = range(dates.dt.year.min(), dates.dt.year.max() + 2)
    cal = holidays.country_holidays("US", years=years)
    hol = pd.DatetimeIndex(sorted(pd.Timestamp(d) for d in cal))
    nxt = hol.searchsorted(dates.to_numpy())
    nxt = np.clip(nxt, 0, len(hol) - 1)
    days_to_holiday = (hol[nxt].to_numpy() - dates.to_numpy()) / np.timedelta64(1, "D")
    feats = pd.DataFrame({
        "month": dates.dt.month,
        "weekday": dates.dt.weekday,
        "holiday_within_7d": ((days_to_holiday >= 0) & (days_to_holiday <= 7)).astype(int),
    }, index=dates.index)
    w = weather.set_index("date")
    feats["temp_mean"] = dates.map(w["temperature_2m_mean"]).to_numpy()
    feats["precipitation"] = dates.map(w["precipitation_sum"]).to_numpy()
    return feats
