"""
SmartSales AI – Explainable Sales Forecasting and Demand Intelligence
---------------------------------------------------------------------
Complete AI & Data Science internship web application built with:
Python, Streamlit, Pandas, XGBoost, Plotly, Scikit-learn, and SHAP.

Key engineering guarantees:
1. Strict CSV validation (Date & Sales columns, invalid dates, missing values,
   duplicate date aggregation, minimum record count check).
2. Chronological 80% train / 20% test split (never shuffled).
3. Zero data leakage: test predictions and future 7-day forecasts are generated
   recursively using only past available or previously predicted sales values.
4. Honest evaluation metrics (MAE, RMSE, R²) computed strictly from actual
   holdout test predictions.
5. Post-evaluation retraining on 100% of historical records for the 7-day
   forecast, paired with SHAP TreeExplainer feature importance and demand alerts.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


SAMPLE_DATA_PATH = Path(__file__).resolve().parent / "sales_data.csv"
MIN_REQUIRED_ROWS = 30
FORECAST_HORIZON_DAYS = 7
DEMAND_THRESHOLD_PCT = 10.0  # +/-10% vs historical average for demand alerts

FEATURE_COLUMNS = [
    "day_index",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
]

FEATURE_LABELS = {
    "day_index": "Long-Term Trend (day_index)",
    "day_of_week": "Day of Week",
    "day_of_month": "Day of Month",
    "month": "Month (Seasonality)",
    "is_weekend": "Fri–Sun Weekend Indicator",
    "lag_1": "Previous Day Sales (lag_1)",
    "lag_7": "Previous Week Sales (lag_7)",
    "rolling_mean_7": "7-Day Rolling Average",
}


def inject_custom_css() -> None:
    """Apply dark navy/black theme with neon purple, cyan, and green accents."""
    st.markdown(
        """
        <style>
        /* Global Dark Background */
        .stApp {
            background: radial-gradient(circle at 12% 10%, rgba(168, 85, 247, 0.10), transparent 36%),
                        radial-gradient(circle at 88% 15%, rgba(34, 211, 238, 0.09), transparent 34%),
                        linear-gradient(180deg, #060913 0%, #090E1D 100%);
            color: #E2E8F0;
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #090D1A 0%, #0D1326 100%);
            border-right: 1px solid rgba(168, 85, 247, 0.25);
        }
        section[data-testid="stSidebar"] .stMarkdown,
        section[data-testid="stSidebar"] label {
            color: #CBD5E1;
        }

        /* Main Header */
        .hero-title {
            font-size: 2.35rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #F8FAFC 0%, #22D3EE 55%, #A855F7 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.2rem;
            line-height: 1.15;
        }
        .hero-subtitle {
            color: #94A3B8;
            font-size: 1.0rem;
            margin-bottom: 1.25rem;
        }

        /* Sidebar Brand Card */
        .brand-box {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 14px;
            border-radius: 14px;
            background: linear-gradient(135deg, rgba(168, 85, 247, 0.16), rgba(34, 211, 238, 0.10));
            border: 1px solid rgba(168, 85, 247, 0.35);
            margin-bottom: 18px;
        }
        .brand-icon {
            width: 40px;
            height: 40px;
            border-radius: 10px;
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid rgba(34, 211, 238, 0.45);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .brand-name {
            font-size: 1.08rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.2;
        }
        .brand-tag {
            font-size: 0.74rem;
            color: #22D3EE;
            letter-spacing: 0.03em;
        }

        /* KPI Metric Cards */
        .kpi-card {
            background: rgba(15, 23, 42, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 16px;
            padding: 18px 20px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
            position: relative;
            overflow: hidden;
            margin-bottom: 10px;
        }
        .kpi-card::before {
            content: "";
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 3px;
        }
        .kpi-cyan::before { background: linear-gradient(90deg, #22D3EE, #0EA5E9); }
        .kpi-purple::before { background: linear-gradient(90deg, #A855F7, #6366F1); }
        .kpi-green::before { background: linear-gradient(90deg, #10B981, #34D399); }
        .kpi-hybrid::before { background: linear-gradient(90deg, #22D3EE, #10B981); }

        .kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #94A3B8;
            margin-bottom: 6px;
            font-weight: 600;
        }
        .kpi-value {
            font-size: 1.72rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 6px;
        }

        /* Section Panels */
        .glass-panel {
            background: rgba(13, 19, 38, 0.78);
            border: 1px solid rgba(56, 189, 248, 0.16);
            border-radius: 16px;
            padding: 18px 22px;
            margin-top: 12px;
            margin-bottom: 16px;
            box-shadow: 0 8px 26px rgba(0, 0, 0, 0.30);
        }
        .panel-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #F1F5F9;
            margin-bottom: 4px;
        }
        .panel-caption {
            font-size: 0.86rem;
            color: #94A3B8;
        }

        /* Badges & Status Pills */
        .pill {
            display: inline-block;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }
        .pill-synthetic {
            background: rgba(168, 85, 247, 0.16);
            color: #D8B4FE;
            border: 1px solid rgba(168, 85, 247, 0.40);
        }
        .pill-custom {
            background: rgba(34, 211, 238, 0.15);
            color: #67E8F9;
            border: 1px solid rgba(34, 211, 238, 0.40);
        }
        .pill-ready {
            background: rgba(245, 158, 11, 0.15);
            color: #FCD34D;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }
        .pill-trained {
            background: rgba(16, 185, 129, 0.16);
            color: #6EE7B7;
            border: 1px solid rgba(16, 185, 129, 0.45);
        }

        /* Demand Alerts */
        .alert-high {
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.40);
            border-left: 4px solid #10B981;
            border-radius: 12px;
            padding: 12px 16px;
            margin-bottom: 10px;
            color: #D1FAE5;
        }
        .alert-low {
            background: rgba(244, 63, 94, 0.11);
            border: 1px solid rgba(244, 63, 94, 0.38);
            border-left: 4px solid #FB7185;
            border-radius: 12px;
            padding: 12px 16px;
            margin-bottom: 10px;
            color: #FFE4E6;
        }
        .alert-normal {
            background: rgba(34, 211, 238, 0.10);
            border: 1px solid rgba(34, 211, 238, 0.35);
            border-left: 4px solid #22D3EE;
            border-radius: 12px;
            padding: 12px 16px;
            margin-bottom: 10px;
            color: #CFFAFE;
        }

        /* Primary Button Neon Gradient */
        div.stButton > button[kind="primary"],
        div.stDownloadButton > button {
            background: linear-gradient(90deg, #7C3AED 0%, #06B6D4 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.55rem 1.25rem;
            box-shadow: 0 4px 18px rgba(124, 58, 237, 0.35);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div.stButton > button[kind="primary"]:hover,
        div.stDownloadButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 22px rgba(34, 211, 238, 0.45);
        }

        /* Evaluation Mini Cards */
        .eval-card {
            background: rgba(15, 23, 42, 0.90);
            border: 1px solid rgba(168, 85, 247, 0.25);
            border-radius: 12px;
            padding: 14px 16px;
            text-align: center;
        }
        .eval-label {
            font-size: 0.75rem;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        .eval-val {
            font-size: 1.45rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-top: 4px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str, accent: str) -> None:
    """Render a styled neon KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card {accent}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_and_validate_csv(file_source: Any) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load a CSV file or path, validate required Date and Sales columns,
    remove invalid dates and missing/non-numeric sales, aggregate duplicates,
    and sort records chronologically.
    """
    notes: List[str] = []

    try:
        raw_df = pd.read_csv(file_source)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The uploaded CSV file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Could not parse the CSV file: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(
            "Unable to decode the CSV file. Please save it with UTF-8 encoding."
        ) from exc
    except Exception as exc:
        raise ValueError(f"Failed to read CSV file: {exc}") from exc

    if raw_df.empty:
        raise ValueError("The CSV file contains headers but no data rows.")

    raw_df.columns = raw_df.columns.astype(str).str.strip()
    required_cols = {"Date", "Sales"}
    missing_cols = sorted(required_cols - set(raw_df.columns))
    if missing_cols:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Found columns: {', '.join(raw_df.columns)}. "
            "Please provide a CSV with exact 'Date' and 'Sales' columns."
        )

    df = raw_df[["Date", "Sales"]].copy()
    initial_rows = len(df)

    # Validate Date parsing
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    invalid_dates = int(df["Date"].isna().sum())
    if invalid_dates > 0:
        notes.append(f"Removed {invalid_dates} row(s) with invalid or missing Date values.")
        df = df.dropna(subset=["Date"])

    # Validate numeric Sales values
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
    df.loc[~np.isfinite(df["Sales"]), "Sales"] = np.nan
    invalid_sales = int(df["Sales"].isna().sum())
    if invalid_sales > 0:
        notes.append(
            f"Removed {invalid_sales} row(s) with missing or non-numeric Sales values."
        )
        df = df.dropna(subset=["Sales"])

    if df.empty:
        raise ValueError(
            "No valid rows remained after removing invalid dates and missing sales."
        )

    df = df.sort_values("Date").reset_index(drop=True)

    # Combine duplicate dates by summing daily sales
    duplicate_dates = int(df["Date"].duplicated().sum())
    if duplicate_dates > 0:
        df = df.groupby("Date", as_index=False)["Sales"].sum()
        df = df.sort_values("Date").reset_index(drop=True)
        notes.append(
            f"Merged {duplicate_dates} duplicate date row(s) by summing daily Sales."
        )

    negative_sales = int((df["Sales"] < 0).sum())
    if negative_sales > 0:
        notes.append(f"Detected {negative_sales} negative Sales value(s) in dataset.")

    if len(df) < MIN_REQUIRED_ROWS:
        raise ValueError(
            f"Only {len(df)} valid daily record(s) remained out of {initial_rows}. "
            f"At least {MIN_REQUIRED_ROWS} valid daily records are required for "
            "80/20 chronological splitting and 7-day lag features."
        )

    report = {
        "initial_rows": initial_rows,
        "valid_rows": len(df),
        "invalid_dates": invalid_dates,
        "invalid_sales": invalid_sales,
        "duplicate_dates": duplicate_dates,
        "negative_sales": negative_sales,
        "notes": notes,
    }
    return df, report


def build_feature_matrix(
    df: pd.DataFrame,
    origin_date: pd.Timestamp,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Build supervised ML features strictly from calendar dates and prior sales:
    - Date features: day_index, day_of_week, day_of_month, month, is_weekend
    - Lag features: lag_1, lag_7, rolling_mean_7 (computed via shift(1))
    """
    work = df.copy()
    work["day_index"] = (work["Date"] - origin_date).dt.days.astype(float)
    work["day_of_week"] = work["Date"].dt.day_of_week.astype(float)
    work["day_of_month"] = work["Date"].dt.day.astype(float)
    work["month"] = work["Date"].dt.month.astype(float)
    work["is_weekend"] = (work["day_of_week"] >= 4).astype(float)

    work["lag_1"] = work["Sales"].shift(1)
    work["lag_7"] = work["Sales"].shift(7)
    work["rolling_mean_7"] = work["Sales"].shift(1).rolling(window=7).mean()

    work = work.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    return work[FEATURE_COLUMNS], work["Sales"]


def build_single_step_frame(
    target_date: pd.Timestamp,
    origin_date: pd.Timestamp,
    sales_history: List[float],
) -> pd.DataFrame:
    """Create a 1-row feature DataFrame using only target_date and past history."""
    dow = float(target_date.day_of_week)
    row = {
        "day_index": float((target_date - origin_date).days),
        "day_of_week": dow,
        "day_of_month": float(target_date.day),
        "month": float(target_date.month),
        "is_weekend": 1.0 if dow >= 4.0 else 0.0,
        "lag_1": float(sales_history[-1]),
        "lag_7": float(sales_history[-7]),
        "rolling_mean_7": float(np.mean(sales_history[-7:])),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def recursive_predict(
    model: XGBRegressor,
    future_dates: List[pd.Timestamp],
    origin_date: pd.Timestamp,
    initial_history: List[float],
) -> np.ndarray:
    """
    Predict step-by-step recursively. Each prediction is appended to history
    so subsequent steps never read future actual sales.
    """
    history = list(initial_history)
    preds: List[float] = []

    for d in future_dates:
        x_step = build_single_step_frame(d, origin_date, history)
        y_hat = max(0.0, float(model.predict(x_step)[0]))
        preds.append(y_hat)
        history.append(y_hat)

    return np.array(preds, dtype=float)


def create_xgb_regressor() -> XGBRegressor:
    """Instantiate a configured XGBoost Regressor for daily sales forecasting."""
    return XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
    )


def train_evaluate_and_forecast(df: pd.DataFrame) -> Dict[str, Any]:
    """
    1. Sort chronologically and split 80% train / 20% test (no shuffling).
    2. Train XGBRegressor on training split and evaluate recursively on test split
       without data leakage (calculating MAE, RMSE, and R² from real test outputs).
    3. Retrain XGBRegressor on 100% of historical records.
    4. Compute SHAP feature importance via TreeExplainer.
    5. Generate recursive next-7-days forecast from latest historical sales.
    """
    sorted_df = df.sort_values("Date").reset_index(drop=True)
    split_idx = int(len(sorted_df) * 0.8)

    train_df = sorted_df.iloc[:split_idx].copy()
    test_df = sorted_df.iloc[split_idx:].copy()
    origin_date = train_df["Date"].iloc[0]

    X_train, y_train = build_feature_matrix(train_df, origin_date)
    if len(X_train) < 15:
        raise ValueError(
            "Not enough training records remain after building 7-day lag features."
        )

    # Step 1: Fit evaluation model on 80% training split
    eval_model = create_xgb_regressor()
    eval_model.fit(X_train, y_train)

    # Step 2: Leakage-free recursive evaluation on 20% test split
    y_test_pred = recursive_predict(
        model=eval_model,
        future_dates=test_df["Date"].tolist(),
        origin_date=origin_date,
        initial_history=train_df["Sales"].tolist(),
    )
    y_test_actual = test_df["Sales"].to_numpy(dtype=float)

    mae = float(mean_absolute_error(y_test_actual, y_test_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test_actual, y_test_pred)))
    r2 = float(r2_score(y_test_actual, y_test_pred))

    test_results = pd.DataFrame(
        {
            "Date": test_df["Date"].values,
            "Actual_Sales": y_test_actual,
            "Predicted_Sales": np.round(y_test_pred, 2),
        }
    )

    # Step 3: Retrain on all available historical records after evaluation
    X_full, y_full = build_feature_matrix(sorted_df, origin_date)
    final_model = create_xgb_regressor()
    final_model.fit(X_full, y_full)

    # Step 4: SHAP global feature importance on the retrained model
    explainer = shap.TreeExplainer(final_model)
    shap_sample = X_full.tail(min(len(X_full), 250))
    shap_values = explainer.shap_values(shap_sample)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    shap_importance_df = (
        pd.DataFrame(
            {
                "Feature": FEATURE_COLUMNS,
                "Label": [FEATURE_LABELS[col] for col in FEATURE_COLUMNS],
                "Mean_Abs_SHAP": np.round(mean_abs_shap, 2),
            }
        )
        .sort_values("Mean_Abs_SHAP", ascending=True)
        .reset_index(drop=True)
    )

    # Step 5: Recursive next 7 days forecast seeded from full historical sales
    last_date = sorted_df["Date"].iloc[-1]
    future_dates = [
        last_date + pd.Timedelta(days=offset)
        for offset in range(1, FORECAST_HORIZON_DAYS + 1)
    ]
    future_preds = recursive_predict(
        model=final_model,
        future_dates=future_dates,
        origin_date=origin_date,
        initial_history=sorted_df["Sales"].tolist(),
    )

    hist_avg = float(sorted_df["Sales"].mean())
    pct_diff = ((future_preds - hist_avg) / hist_avg * 100.0) if hist_avg > 0 else np.zeros_like(future_preds)

    signals: List[str] = []
    for diff in pct_diff:
        if diff >= DEMAND_THRESHOLD_PCT:
            signals.append("High Demand")
        elif diff <= -DEMAND_THRESHOLD_PCT:
            signals.append("Low Demand")
        else:
            signals.append("Normal")

    forecast_df = pd.DataFrame(
        {
            "Date": [d.strftime("%Y-%m-%d") for d in future_dates],
            "Day": [d.strftime("%A") for d in future_dates],
            "Predicted_Sales": np.round(future_preds, 2),
            "vs_Hist_Avg_%": np.round(pct_diff, 2),
            "Demand_Signal": signals,
        }
    )

    return {
        "train_count": len(train_df),
        "test_count": len(test_df),
        "full_trained_rows": len(X_full),
        "train_range": f"{train_df['Date'].iloc[0].strftime('%Y-%m-%d')} to {train_df['Date'].iloc[-1].strftime('%Y-%m-%d')}",
        "test_range": f"{test_df['Date'].iloc[0].strftime('%Y-%m-%d')} to {test_df['Date'].iloc[-1].strftime('%Y-%m-%d')}",
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "test_results": test_results,
        "shap_importance": shap_importance_df,
        "forecast_df": forecast_df,
        "forecast_total": float(np.sum(future_preds)),
        "hist_avg": hist_avg,
    }


def apply_dark_plotly_layout(fig: go.Figure, title: str, y_title: str = "Sales") -> go.Figure:
    """Apply consistent dark neon styling to all Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#F8FAFC")),
        paper_bgcolor="rgba(13, 19, 38, 0.0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(color="#CBD5E1", size=12),
        xaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.10)",
            linecolor="rgba(148, 163, 184, 0.25)",
            zeroline=False,
        ),
        yaxis=dict(
            title=y_title,
            gridcolor="rgba(148, 163, 184, 0.10)",
            linecolor="rgba(148, 163, 184, 0.25)",
            zeroline=False,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
        hovermode="x unified",
        margin=dict(l=20, r=20, t=55, b=25),
        height=390,
    )
    return fig


def plot_historical_trend(df: pd.DataFrame) -> go.Figure:
    """Historical actual sales alongside a 7-day moving average."""
    ma7 = df["Sales"].rolling(window=7).mean()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Sales"],
            mode="lines",
            name="Actual Sales",
            line=dict(color="#22D3EE", width=1.8),
            fill="tozeroy",
            fillcolor="rgba(34, 211, 238, 0.08)",
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Actual Sales: %{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=ma7,
            mode="lines",
            name="7-Day Moving Average",
            line=dict(color="#A855F7", width=2.6),
            hovertemplate="Date: %{x|%Y-%m-%d}<br>7-Day Avg: %{y:,.2f}<extra></extra>",
        )
    )
    return apply_dark_plotly_layout(fig, "Historical Sales Trend & 7-Day Moving Average")


def plot_actual_vs_predicted(test_results: pd.DataFrame) -> go.Figure:
    """Compare actual test sales against leakage-free recursive XGBoost predictions."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=test_results["Date"],
            y=test_results["Actual_Sales"],
            mode="lines",
            name="Actual Sales (Test)",
            line=dict(color="#22D3EE", width=2.2),
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Actual: %{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_results["Date"],
            y=test_results["Predicted_Sales"],
            mode="lines",
            name="XGBoost Predicted (Recursive)",
            line=dict(color="#A855F7", width=2.4, dash="dash"),
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Predicted: %{y:,.2f}<extra></extra>",
        )
    )
    return apply_dark_plotly_layout(
        fig, "Actual vs Predicted Sales (20% Chronological Test Set)"
    )


def plot_shap_importance(shap_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of mean absolute SHAP values."""
    fig = go.Figure(
        go.Bar(
            x=shap_df["Mean_Abs_SHAP"],
            y=shap_df["Label"],
            orientation="h",
            marker=dict(
                color=shap_df["Mean_Abs_SHAP"],
                colorscale=[[0.0, "#22D3EE"], [0.55, "#8B5CF6"], [1.0, "#10B981"]],
            ),
            hovertemplate="%{y}<br>Mean |SHAP|: %{x:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text="SHAP Feature Importance (Global Impact on Predictions)",
            font=dict(size=16, color="#F8FAFC"),
        ),
        paper_bgcolor="rgba(13, 19, 38, 0.0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(color="#CBD5E1", size=12),
        xaxis=dict(
            title="Mean |SHAP Value| (Impact Magnitude on Sales)",
            gridcolor="rgba(148, 163, 184, 0.10)",
            zeroline=False,
        ),
        yaxis=dict(title="", gridcolor="rgba(148, 163, 184, 0.05)"),
        margin=dict(l=20, r=20, t=55, b=35),
        height=390,
    )
    return fig


def plot_forecast_chart(
    df: pd.DataFrame, forecast_df: pd.DataFrame, hist_avg: float
) -> go.Figure:
    """Plot recent 30 days historical sales and next 7 days recursive forecast."""
    recent_df = df.tail(30).copy()
    forecast_dates = pd.to_datetime(forecast_df["Date"])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recent_df["Date"],
            y=recent_df["Sales"],
            mode="lines+markers",
            name="Recent Historical Sales",
            line=dict(color="#22D3EE", width=2.2),
            marker=dict(size=5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_dates,
            y=forecast_df["Predicted_Sales"],
            mode="lines+markers",
            name="Next 7 Days Forecast",
            line=dict(color="#10B981", width=3.0),
            marker=dict(size=9, symbol="diamond", color="#34D399"),
        )
    )
    fig.add_hline(
        y=hist_avg,
        line_dash="dot",
        line_color="#A855F7",
        annotation_text=f"Hist. Avg ({hist_avg:,.1f})",
        annotation_font_color="#D8B4FE",
    )
    return apply_dark_plotly_layout(fig, "Next 7 Days Sales Forecast vs Recent Trend")


def plot_weekly_pattern(df: pd.DataFrame) -> go.Figure:
    """Average sales by day of week for the Dataset view."""
    day_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    temp = df.copy()
    temp["Day"] = temp["Date"].dt.day_name()
    grouped = temp.groupby("Day")["Sales"].mean().reindex(day_order).reset_index()

    fig = go.Figure(
        go.Bar(
            x=grouped["Day"],
            y=grouped["Sales"],
            marker=dict(
                color=["#22D3EE", "#22D3EE", "#38BDF8", "#818CF8", "#A855F7", "#10B981", "#34D399"]
            ),
            hovertemplate="%{x}<br>Avg Sales: %{y:,.2f}<extra></extra>",
        )
    )
    return apply_dark_plotly_layout(fig, "Average Sales by Day of Week", "Average Sales")


def render_demand_alerts(forecast_df: pd.DataFrame, hist_avg: float) -> None:
    """Render high-demand and low-demand alerts relative to historical average."""
    high_days = forecast_df[forecast_df["Demand_Signal"] == "High Demand"]
    low_days = forecast_df[forecast_df["Demand_Signal"] == "Low Demand"]

    if not high_days.empty:
        items = ", ".join(
            f"{r['Date']} ({r['Day'][:3]}: +{r['vs_Hist_Avg_%']:.1f}%)"
            for _, r in high_days.iterrows()
        )
        st.markdown(
            f"""
            <div class="alert-high">
                <strong>High-Demand Alert (+{DEMAND_THRESHOLD_PCT:.0f}%+ above historical avg {hist_avg:,.2f}):</strong>
                Prepare extra inventory and staffing for: {items}.
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not low_days.empty:
        items = ", ".join(
            f"{r['Date']} ({r['Day'][:3]}: {r['vs_Hist_Avg_%']:.1f}%)"
            for _, r in low_days.iterrows()
        )
        st.markdown(
            f"""
            <div class="alert-low">
                <strong>Low-Demand Alert (-{DEMAND_THRESHOLD_PCT:.0f}%+ below historical avg {hist_avg:,.2f}):</strong>
                Consider targeted promotions or leaner stock on: {items}.
            </div>
            """,
            unsafe_allow_html=True,
        )

    if high_days.empty and low_days.empty:
        peak_row = forecast_df.loc[forecast_df["Predicted_Sales"].idxmax()]
        trough_row = forecast_df.loc[forecast_df["Predicted_Sales"].idxmin()]
        st.markdown(
            f"""
            <div class="alert-normal">
                <strong>Balanced Demand Outlook:</strong> All 7 forecast days remain within
                &plusmn;{DEMAND_THRESHOLD_PCT:.0f}% of the historical daily average ({hist_avg:,.2f}).
                Peak day: <strong>{peak_row['Date']} ({peak_row['Day']})</strong> at {peak_row['Predicted_Sales']:,.2f};
                lowest day: <strong>{trough_row['Date']} ({trough_row['Day']})</strong> at {trough_row['Predicted_Sales']:,.2f}.
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    """Application entrypoint for SmartSales AI."""
    st.set_page_config(
        page_title="SmartSales AI – Sales Prediction System",
        page_icon="📈",
        layout="wide",
    )
    inject_custom_css()

    # --- Sidebar: Brand, Navigation, Data Source ---
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-box">
                <div class="brand-icon">
                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none"
                         xmlns="http://www.w3.org/2000/svg">
                        <path d="M3 17L9 11L13 15L21 7" stroke="#22D3EE" stroke-width="2.4"
                              stroke-linecap="round" stroke-linejoin="round"/>
                        <path d="M16 7H21V12" stroke="#10B981" stroke-width="2.4"
                              stroke-linecap="round" stroke-linejoin="round"/>
                    </svg>
                </div>
                <div>
                    <div class="brand-name">SmartSales AI</div>
                    <div class="brand-tag">Demand Intelligence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=["Dashboard", "Dataset", "About"],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.subheader("Data Source")
        data_option = st.radio(
            "Select dataset:",
            options=[
                "Sample Synthetic Data",
                "Upload Custom CSV",
            ],
        )

        uploaded_file = None
        source_id = "sample"
        if data_option == "Upload Custom CSV":
            uploaded_file = st.file_uploader(
                "Upload CSV (Date, Sales)",
                type=["csv"],
                help="CSV must contain 'Date' and 'Sales' columns with at least 30 valid rows.",
            )
            if uploaded_file is not None:
                source_id = f"upload:{uploaded_file.name}:{uploaded_file.size}"
            else:
                source_id = "upload:none"

    # --- Load & Validate Active Dataset ---
    if data_option == "Upload Custom CSV" and uploaded_file is None:
        st.markdown('<div class="hero-title">Sales Prediction System</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="hero-subtitle">SmartSales AI &ndash; Explainable Sales Forecasting and Demand Intelligence</div>',
            unsafe_allow_html=True,
        )
        st.info(
            "Upload a CSV file with `Date` and `Sales` columns in the left sidebar, "
            "or switch back to **Sample Synthetic Data**."
        )
        st.stop()

    if data_option == "Sample Synthetic Data" and not SAMPLE_DATA_PATH.exists():
        # Auto-generate the synthetic dataset on first run (needed for
        # Streamlit Community Cloud where generate_data.py isn't run manually)
        from generate_data import generate_synthetic_sales

        auto_df = generate_synthetic_sales(start_date="2024-01-01", num_days=730, seed=42)
        auto_df.to_csv(SAMPLE_DATA_PATH, index=False)
        st.toast("Auto-generated synthetic sales_data.csv (730 days).", icon="✅")

    if st.session_state.get("active_source_id") != source_id:
        st.session_state["active_source_id"] = source_id
        st.session_state.pop("ml_results", None)

    try:
        file_input = uploaded_file if uploaded_file is not None else SAMPLE_DATA_PATH
        df, report = load_and_validate_csv(file_input)
    except ValueError as err:
        st.markdown('<div class="hero-title">Sales Prediction System</div>', unsafe_allow_html=True)
        st.error(f"CSV Validation Error: {err}")
        st.stop()

    results = st.session_state.get("ml_results")

    # =========================================================================
    # PAGE 1: DASHBOARD
    # =========================================================================
    if page == "Dashboard":
        badge_html = (
            '<span class="pill pill-synthetic">Sample Dataset: 100% Synthetic Data (sales_data.csv)</span>'
            if data_option == "Sample Synthetic Data"
            else f'<span class="pill pill-custom">Custom Dataset: {uploaded_file.name}</span>'
        )
        st.markdown(
            f"""
            <div class="hero-title">Sales Prediction System</div>
            <div class="hero-subtitle">
                SmartSales AI &ndash; Explainable Sales Forecasting and Demand Intelligence &nbsp; {badge_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        for note in report["notes"]:
            st.warning(note)

        # --- Four Top Metric Cards ---
        total_sales = float(df["Sales"].sum())
        avg_sales = float(df["Sales"].mean())
        r2_display = f"{results['r2']:.4f}" if results is not None else "Not Trained"
        r2_sub = (
            f"Test split ({results['test_count']} days)"
            if results is not None
            else "Click Train Model below"
        )
        forecast_total_display = (
            f"{results['forecast_total']:,.2f}" if results is not None else "Not Trained"
        )
        forecast_sub = (
            "Sum of next 7 predicted days"
            if results is not None
            else "Click Train Model below"
        )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "Total Sales",
                f"{total_sales:,.2f}",
                f"{len(df):,} valid daily records",
                "kpi-cyan",
            )
        with k2:
            render_kpi_card(
                "Average Daily Sales",
                f"{avg_sales:,.2f}",
                f"Range: {df['Sales'].min():,.0f} – {df['Sales'].max():,.0f}",
                "kpi-purple",
            )
        with k3:
            render_kpi_card("Model R² Score", r2_display, r2_sub, "kpi-green")
        with k4:
            render_kpi_card(
                "Next 7 Days Forecast Total",
                forecast_total_display,
                forecast_sub,
                "kpi-hybrid",
            )

        # --- Historical Sales Trend Chart ---
        st.markdown(
            """
            <div class="glass-panel">
                <div class="panel-title">Historical Sales Trend</div>
                <div class="panel-caption">
                    Daily observed sales compared against the 7-day rolling moving average.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(plot_historical_trend(df), width="stretch")

        # --- Model Training Panel ---
        status_pill = (
            '<span class="pill pill-trained">Trained &amp; Evaluated (80/20 Split) + Retrained on 100% Data</span>'
            if results is not None
            else '<span class="pill pill-ready">Ready to Train</span>'
        )
        st.markdown(
            f"""
            <div class="glass-panel">
                <div class="panel-title">XGBoost Regressor Training &amp; Evaluation &nbsp; {status_pill}</div>
                <div class="panel-caption">
                    Chronological 80% train / 20% test split (no shuffling) with recursive multi-day testing
                    to prevent data leakage, followed by full-history retraining and SHAP explanation.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        train_col, info_col = st.columns([1, 3])
        with train_col:
            train_clicked = st.button("Train Model", type="primary", width="stretch")
        with info_col:
            if results is None:
                st.caption(
                    "Click **Train Model** to fit XGBoost Regressor, evaluate MAE / RMSE / R² on the 20% "
                    "chronological test set, compute SHAP drivers, and forecast the next 7 days."
                )
            else:
                st.caption(
                    f"Evaluated on {results['train_count']} train days ({results['train_range']}) and "
                    f"{results['test_count']} test days ({results['test_range']}); then retrained on "
                    f"all {results['full_trained_rows']} feature rows for the 7-day forecast."
                )

        if train_clicked:
            with st.spinner("Training XGBoost model, evaluating test split, and computing SHAP values..."):
                try:
                    results = train_evaluate_and_forecast(df)
                    st.session_state["ml_results"] = results
                    st.rerun()
                except ValueError as err:
                    st.error(f"Model Training Error: {err}")
                    st.stop()

        if results is not None:
            # Evaluation Metrics Row (MAE, RMSE, R²)
            e1, e2, e3 = st.columns(3)
            with e1:
                st.markdown(
                    f'<div class="eval-card"><div class="eval-label">Test MAE</div><div class="eval-val">{results["mae"]:.2f}</div></div>',
                    unsafe_allow_html=True,
                )
            with e2:
                st.markdown(
                    f'<div class="eval-card"><div class="eval-label">Test RMSE</div><div class="eval-val">{results["rmse"]:.2f}</div></div>',
                    unsafe_allow_html=True,
                )
            with e3:
                st.markdown(
                    f'<div class="eval-card"><div class="eval-label">Test R² Score</div><div class="eval-val">{results["r2"]:.4f}</div></div>',
                    unsafe_allow_html=True,
                )

            st.write("")
            c_left, c_right = st.columns(2)
            with c_left:
                st.plotly_chart(
                    plot_actual_vs_predicted(results["test_results"]),
                    width="stretch",
                )
            with c_right:
                st.plotly_chart(
                    plot_shap_importance(results["shap_importance"]),
                    width="stretch",
                )

            top_drivers = results["shap_importance"].sort_values(
                "Mean_Abs_SHAP", ascending=False
            ).head(3)
            driver_text = ", ".join(
                f"**{r['Label']}** ({r['Mean_Abs_SHAP']:.2f})"
                for _, r in top_drivers.iterrows()
            )
            st.caption(f"Top SHAP drivers influencing predictions: {driver_text}.")

            # --- Next 7 Days Forecast & Demand Alerts ---
            st.markdown(
                """
                <div class="glass-panel">
                    <div class="panel-title">Next 7 Days Forecast &amp; Demand Intelligence</div>
                    <div class="panel-caption">
                        Generated recursively from the full-history XGBoost model using latest actuals and
                        prior predictions. Demand alerts flag days &ge; 10% above or below historical average sales.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            forecast_df = results["forecast_df"]
            render_demand_alerts(forecast_df, results["hist_avg"])

            f_table_col, f_chart_col = st.columns([1.05, 1.55])
            with f_table_col:
                st.dataframe(forecast_df, width="stretch", hide_index=True)
                csv_bytes = forecast_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Forecast CSV",
                    data=csv_bytes,
                    file_name="smartsales_next_7_days_forecast.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with f_chart_col:
                st.plotly_chart(
                    plot_forecast_chart(df, forecast_df, results["hist_avg"]),
                    width="stretch",
                )

    # =========================================================================
    # PAGE 2: DATASET
    # =========================================================================
    elif page == "Dataset":
        st.markdown('<div class="hero-title">Dataset Explorer &amp; Validation</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="hero-subtitle">Inspect data quality, summary statistics, and weekly sales patterns.</div>',
            unsafe_allow_html=True,
        )

        if data_option == "Sample Synthetic Data":
            st.info(
                "Currently viewing `sales_data.csv` — **100% synthetic daily sales data** generated "
                "with growth trends, weekly/annual seasonality, and random noise."
            )
        else:
            st.success(f"Currently viewing uploaded CSV: **{uploaded_file.name}**")

        for note in report["notes"]:
            st.warning(note)

        d1, d2, d3, d4 = st.columns(4)
        with d1:
            render_kpi_card("Raw Rows", f"{report['initial_rows']:,}", "Before validation", "kpi-cyan")
        with d2:
            render_kpi_card("Valid Days", f"{report['valid_rows']:,}", "After cleaning & sort", "kpi-green")
        with d3:
            render_kpi_card(
                "Invalid Dates / Sales",
                f"{report['invalid_dates']} / {report['invalid_sales']}",
                "Automatically removed",
                "kpi-purple",
            )
        with d4:
            render_kpi_card(
                "Duplicate Dates Merged",
                f"{report['duplicate_dates']}",
                "Combined via daily sum",
                "kpi-hybrid",
            )

        col_prev, col_desc = st.columns([1.2, 1])
        with col_prev:
            st.subheader("Data Preview (First 20 Records)")
            preview_df = df.head(20).copy()
            preview_df["Date"] = preview_df["Date"].dt.strftime("%Y-%m-%d")
            st.dataframe(preview_df, width="stretch", hide_index=True)

        with col_desc:
            st.subheader("Statistical Summary")
            desc_df = df["Sales"].describe().round(2).to_frame(name="Sales")
            st.dataframe(desc_df, width="stretch")

        st.plotly_chart(plot_weekly_pattern(df), width="stretch")

    # =========================================================================
    # PAGE 3: ABOUT
    # =========================================================================
    else:
        st.markdown('<div class="hero-title">About SmartSales AI</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="hero-subtitle">Architecture, Methodology, Leakage Prevention &amp; Limitations</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="glass-panel">
                <div class="panel-title">Project Overview</div>
                <div class="panel-caption">
                    SmartSales AI is a beginner-friendly AI &amp; Data Science internship project designed to forecast
                    short-term daily sales and explain model predictions using SHAP values and demand alerts.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            ### Machine Learning Pipeline
            - **Algorithm:** `XGBRegressor` (XGBoost Gradient Boosted Trees).
            - **Feature Engineering:**
              - *Calendar features:* `day_index`, `day_of_week`, `day_of_month`, `month`, `is_weekend`.
              - *Historical lag features:* previous-day sales (`lag_1`), previous-week sales (`lag_7`), and strictly past 7-day rolling mean (`rolling_mean_7`).
            - **Chronological Split & Leakage Prevention:**
              - Data is sorted strictly by `Date` ascending—never randomly shuffled.
              - First **80%** forms the training set; last **20%** forms the holdout test set.
              - During multi-day test evaluation and 7-day future forecasting, predictions are produced **recursively**: each predicted day feeds into subsequent lag features so future actual sales are never used as inputs.
            - **Evaluation & Retraining:**
              - **MAE**, **RMSE**, and **R²** are computed directly from actual recursive test predictions.
              - After honest evaluation, the model is retrained on **100%** of historical data before generating the next 7 days forecast.
            - **Explainability:** `shap.TreeExplainer` quantifies how strongly each calendar and lag feature drives predictions.

            ### Limitations
            - Tree-based models cannot extrapolate unbounded linear trends far beyond historical ranges without regular retraining.
            - Multi-step recursive predictions can accumulate error if unexpected shocks occur.
            - External drivers (promotions, holidays, pricing, stockouts) are not included unless added as features.
            """
        )


if __name__ == "__main__":
    main()
