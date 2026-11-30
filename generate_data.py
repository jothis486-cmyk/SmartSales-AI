"""
Synthetic Sales Dataset Generator for SmartSales AI
---------------------------------------------------
Generates realistic synthetic daily sales data (`sales_data.csv`) containing
at least 365 days (730 days by default) with `Date` and `Sales` columns.

NOTE: All records in `sales_data.csv` are 100% synthetic data created for
educational and demonstration purposes.

Included patterns:
- Steady upward growth trend over time
- Weekly seasonality (higher sales Friday-Sunday, softer Monday-Wednesday)
- Mild annual seasonality wave
- Random daily variation (reproducible via fixed random seed)
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_synthetic_sales(
    start_date: str = "2024-01-01",
    num_days: int = 730,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic daily sales DataFrame with Date and Sales columns."""
    rng = np.random.default_rng(seed)

    dates = pd.date_range(start=start_date, periods=num_days, freq="D")
    day_index = np.arange(num_days, dtype=float)

    # 1. Base level + upward growth trend
    base_sales = 1200.0
    growth_trend = 1.15 * day_index

    # 2. Weekly seasonality (0=Monday ... 6=Sunday)
    weekly_pattern = {
        0: -110.0,  # Monday
        1: -75.0,   # Tuesday
        2: -30.0,   # Wednesday
        3: 35.0,    # Thursday
        4: 155.0,   # Friday
        5: 230.0,   # Saturday
        6: 165.0,   # Sunday
    }
    weekly_seasonality = np.array([weekly_pattern[d.day_of_week] for d in dates])

    # 3. Gentle annual seasonality wave (e.g., Q4 / seasonal uplift)
    annual_seasonality = 110.0 * np.sin(2.0 * np.pi * (day_index - 65.0) / 365.25)

    # 4. Random daily variation
    noise = rng.normal(loc=0.0, scale=65.0, size=num_days)

    sales = base_sales + growth_trend + weekly_seasonality + annual_seasonality + noise
    sales = np.round(np.maximum(sales, 150.0), 2)

    return pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Sales": sales,
        }
    )


def main() -> None:
    """Generate synthetic daily sales data and save it to sales_data.csv."""
    output_path = Path(__file__).resolve().parent / "sales_data.csv"
    df = generate_synthetic_sales(start_date="2024-01-01", num_days=730, seed=42)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} synthetic daily sales records at: {output_path}")
    print(f"Date range: {df['Date'].iloc[0]} to {df['Date'].iloc[-1]}")
    print(
        f"Total Sales: {df['Sales'].sum():,.2f} | "
        f"Mean: {df['Sales'].mean():,.2f} | "
        f"Min: {df['Sales'].min():,.2f} | "
        f"Max: {df['Sales'].max():,.2f}"
    )


if __name__ == "__main__":
    main()
