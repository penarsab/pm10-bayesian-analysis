"""Download hourly weather and PM10 data for the Krakow Zloty Rog study."""

import time

import pandas as pd
import requests

from src.config import config_section, project_path

GIOS_BASE = "https://api.gios.gov.pl/pjp-api/v1/rest"

DATA_CONFIG = config_section("data")
WEATHER_LOCATION = DATA_CONFIG["weather_location"]
LAT = float(WEATHER_LOCATION["latitude"])
LON = float(WEATHER_LOCATION["longitude"])
START_DATE = pd.Timestamp(DATA_CONFIG["start_date"])
END_DATE = pd.Timestamp(DATA_CONFIG["end_date"])
PM10_SENSOR_ID = int(DATA_CONFIG["pm10_station_id"])

RAW_DATA_DIR = project_path(DATA_CONFIG["raw_dir"])
PROCESSED_DATA_DIR = project_path(DATA_CONFIG["processed_dir"])
WEATHER_FILE = RAW_DATA_DIR / "weather_zloty_rog_2020_2024.csv"
PM10_RAW_FILE = RAW_DATA_DIR / "pm10_raw_zloty_rog_2020_2024.csv"
PM10_FILE = PROCESSED_DATA_DIR / "pm10_zloty_rog_2020_2024.csv"
MERGED_FILE = project_path(DATA_CONFIG["modelling_file"])


def download_weather() -> pd.DataFrame:
    print("Downloading weather from Open-Meteo...")

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": START_DATE.date().isoformat(),
        "end_date": END_DATE.date().isoformat(),
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "surface_pressure",
        ],
        "timezone": WEATHER_LOCATION["timezone"],
    }

    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    hourly = response.json()["hourly"]

    weather = pd.DataFrame(
        {
            "datetime": hourly["time"],
            "temp": hourly["temperature_2m"],
            "humidity": hourly["relative_humidity_2m"],
            "windspeed": hourly["wind_speed_10m"],
            "sealevelpressure": hourly["surface_pressure"],
        }
    )

    weather["datetime"] = pd.to_datetime(weather["datetime"]).dt.floor("h")
    weather = weather.drop_duplicates("datetime").sort_values("datetime")
    weather.to_csv(WEATHER_FILE, index=False)

    print("Weather:", weather.shape)
    return weather


def download_pm10() -> pd.DataFrame:
    all_rows = []

    for year in range(START_DATE.year, END_DATE.year + 1):
        print(f"Downloading PM10: {year}")
        page = 0
        year_start = max(START_DATE, pd.Timestamp(year=year, month=1, day=1))
        year_end = min(END_DATE, pd.Timestamp(year=year, month=12, day=31, hour=23))

        while True:
            url = f"{GIOS_BASE}/archivalData/getDataBySensor/{PM10_SENSOR_ID}"
            params = {
                "dateFrom": year_start.strftime("%Y-%m-%d %H:%M"),
                "dateTo": year_end.strftime("%Y-%m-%d %H:%M"),
                "size": 2000,
                "page": page,
            }

            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            data = response.json()
            rows = data.get("Lista archiwalnych wynikow pomiarow", [])
            if not rows:
                rows = data.get("Lista archiwalnych wyników pomiarów", [])
            total_pages = data.get("totalPages")

            print(f"  page {page + 1}/{total_pages}, rows: {len(rows)}")
            all_rows.extend(rows)

            if total_pages is not None and page >= total_pages - 1:
                break
            if len(rows) == 0:
                break

            page += 1
            time.sleep(1)

    pm10_raw = pd.DataFrame(all_rows)
    pm10_raw.to_csv(PM10_RAW_FILE, index=False)

    value_column = next(col for col in pm10_raw.columns if col.startswith("Warto"))
    pm10 = pm10_raw[["Data", value_column]].copy()
    pm10.columns = ["datetime", "PM10"]

    pm10["datetime"] = pd.to_datetime(pm10["datetime"]).dt.floor("h")
    pm10["PM10"] = pd.to_numeric(pm10["PM10"], errors="coerce")
    pm10 = pm10.dropna(subset=["PM10"])
    pm10 = pm10.drop_duplicates("datetime").sort_values("datetime")
    pm10.to_csv(PM10_FILE, index=False)

    print("PM10:", pm10.shape)
    return pm10


def merge_data(weather: pd.DataFrame, pm10: pd.DataFrame) -> pd.DataFrame:
    final = pd.merge(weather, pm10, on="datetime", how="inner")
    final = final[["datetime", "temp", "humidity", "windspeed", "sealevelpressure", "PM10"]]
    final = final.sort_values("datetime")
    final.to_csv(MERGED_FILE, index=False)

    print("\nReady file:")
    print(MERGED_FILE.name)
    print(final.shape)
    print(final.head())
    print(final.tail())
    print(final.isna().sum())

    return final


def main() -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    weather = download_weather()
    pm10 = download_pm10()
    merge_data(weather, pm10)


if __name__ == "__main__":
    main()
