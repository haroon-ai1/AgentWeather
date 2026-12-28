# Exploratory Data Analysis

Data: 17,521 hourly rows from 2024-12-29 to 2026-12-29 (Islamabad, local time Asia/Karachi).

## Summary statistics

| metric               |   count |   mean |   std |   min |   p05 |   median |    p95 |    max |   imputed_% |   lag24_autocorr |
|:---------------------|--------:|-------:|------:|------:|------:|---------:|-------:|-------:|------------:|-----------------:|
| AQI (US EPA)         |   17521 | 114.64 | 31.05 |  52   | 70    |   110    | 164    | 209    |           0 |             0.81 |
| Temperature (°C)     |   17521 |  21.99 |  7.92 |   2.8 |  9.2  |    23    |  34.1  |  44.3  |           0 |             0.97 |
| Precipitation (mm/h) |   17521 |   0.12 |  0.67 |   0   |  0    |     0    |   0.5  |  15.9  |           0 |             0.08 |
| Humidity (%)         |   17521 |  59.69 | 20.96 |   7   | 22    |    62    |  91    | 100    |           0 |             0.85 |
| UV index             |   17521 |   1.28 |  2.13 |   0   |  0    |     0    |   6.35 |  10.7  |           0 |             0.94 |
| Wind speed (m/s)     |   17521 |   1.74 |  1    |   0   |  0.42 |     1.58 |   3.57 |   9.07 |           0 |             0.27 |

## Imputation share (% of hours by method)

|                  |   observed (primary source) |   secondary source |
|:-----------------|----------------------------:|-------------------:|
| aqi              |                        99.9 |                0.1 |
| temperature_c    |                       100   |                0   |
| precipitation_mm |                       100   |                0   |
| humidity_pct     |                       100   |                0   |
| uv_index         |                       100   |                0   |
| wind_speed_ms    |                       100   |                0   |
| pm2_5            |                       100   |                0   |
| wind_dir_deg     |                       100   |                0   |
| pressure_hpa     |                       100   |                0   |
| cloud_cover_pct  |                       100   |                0   |

## Key observations

- **AQI (US EPA)** peaks around 17:00 local and is highest in month 12 (lowest in month 4); lag-24h autocorrelation 0.81 — a strong persistence baseline to beat.
- **Temperature (°C)** peaks around 14:00 local and is highest in month 6 (lowest in month 1); lag-24h autocorrelation 0.97 — a strong persistence baseline to beat.
- **Precipitation (mm/h)** peaks around 03:00 local and is highest in month 7 (lowest in month 1); lag-24h autocorrelation 0.08.
- **Humidity (%)** peaks around 06:00 local and is highest in month 8 (lowest in month 5); lag-24h autocorrelation 0.85 — a strong persistence baseline to beat.
- **UV index** peaks around 12:00 local and is highest in month 5 (lowest in month 12); lag-24h autocorrelation 0.94 — a strong persistence baseline to beat.
- **Wind speed (m/s)** peaks around 15:00 local and is highest in month 4 (lowest in month 11); lag-24h autocorrelation 0.27.
- Only 11.7% of hours are rainy (≥ 0.1 mm), so precipitation is zero-inflated: rain probability is modelled as a separate classification target.
- AQI correlates -0.09 with wind speed (ventilation), -0.05 with temperature and +0.06 with humidity.

## Figures

### Daily mean of each metric over the full history (seasonality and trend).

![Daily mean of each metric over the full history (seasonality and trend).](trend_daily.png)

### Hourly value distributions (note the zero-inflated precipitation and the skewed AQI).

![Hourly value distributions (note the zero-inflated precipitation and the skewed AQI).](distributions.png)

### Average by hour of day (local time).

![Average by hour of day (local time).](diurnal_profile.png)

### Average by month (winter smog, monsoon rain, summer UV).

![Average by month (winter smog, monsoon rain, summer UV).](monthly_profile.png)

### Autocorrelation up to 72 h. The value at lag 24 h is what the naive baseline exploits.

![Autocorrelation up to 72 h. The value at lag 24 h is what the naive baseline exploits.](autocorrelation.png)

### Pearson correlation between observed variables.

![Pearson correlation between observed variables.](correlation.png)

### Value now vs value 24 h later (points on the diagonal = persistence works).

![Value now vs value 24 h later (points on the diagonal = persistence works).](persistence_scatter.png)
