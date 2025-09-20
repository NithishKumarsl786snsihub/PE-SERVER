import pandas as pd
import numpy as np

def _normalize_header(name: str) -> str:
    name = str(name).lower().strip()
    for ch in [" ", "-", "/", "\\", "."]:
        name = name.replace(ch, "_")
    return name

def infer_and_standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df

    normalized_map = {col: _normalize_header(col) for col in df.columns}
    inverse_map = {v: k for k, v in normalized_map.items()}

    synonyms = {
        "price": {"price", "unit_price", "selling_price", "sale_price", "avg_price", "average_price", "mrp", "price_inr", "price_usd", "retail_price"},
        "quantity": {"quantity", "qty", "units", "units_sold", "sales_units", "sales_volume", "sales", "demand", "order_qty", "orders", "sold_qty", "quantitysold", "quantity_sold", "qty_sold", "qtysold", "sold_units", "volume", "amount", "count"},
        "date": {"date", "order_date", "transaction_date", "sale_date", "day"},
        "region": {"region", "state", "area", "market", "city"},
        "season": {"season"},
        "holiday": {"holiday", "is_holiday", "festival", "festival_flag", "promotion_flag"},
        "weather": {"weather", "weather_condition"},
    }

    feature_df = df.copy()

    def pick_source(target: str):
        for syn in synonyms[target]:
            if syn in inverse_map:
                return inverse_map[syn]
        return None

    col_price = pick_source("price")
    col_quantity = pick_source("quantity")

    if col_price is not None and "price" not in feature_df.columns:
        feature_df["price"] = pd.to_numeric(feature_df[col_price], errors="coerce")
    if col_quantity is not None and "quantity" not in feature_df.columns:
        feature_df["quantity"] = pd.to_numeric(feature_df[col_quantity], errors="coerce")

    if "quantity" not in feature_df.columns and "price" in feature_df.columns:
        for revenue_key in ["revenue", "revenue_inr", "sales_amount", "sales_value", "turnover", "profit_inr"]:
            if revenue_key in inverse_map:
                try:
                    feature_df["quantity"] = (
                        pd.to_numeric(feature_df[inverse_map[revenue_key]], errors="coerce") /
                        pd.to_numeric(feature_df["price"], errors="coerce")
                    )
                    break
                except Exception:
                    pass

    col_date = pick_source("date")
    if col_date is not None and "date" not in feature_df.columns:
        feature_df["date"] = pd.to_datetime(feature_df[col_date], errors="coerce")
    elif "date" not in feature_df.columns:
        # If no date column found, create a dummy date column
        feature_df["date"] = pd.to_datetime("2023-01-01")

    col_region = pick_source("region")
    if col_region is not None and "region" not in feature_df.columns:
        feature_df["region"] = feature_df[col_region].astype(str)

    col_season = pick_source("season")
    if col_season is not None and "season" not in feature_df.columns:
        feature_df["season"] = feature_df[col_season].astype(str)

    col_holiday = pick_source("holiday")
    if col_holiday is not None and "holiday" not in feature_df.columns:
        val = feature_df[col_holiday]
        feature_df["holiday"] = val if val.dtype == bool else val.astype(str)

    col_weather = pick_source("weather")
    if col_weather is not None and "weather" not in feature_df.columns:
        feature_df["weather"] = feature_df[col_weather].astype(str)

    return feature_df



def quantity_weighted_median_price(df: pd.DataFrame, window_days: int = 60) -> float:
    """Compute a robust, quantity-weighted median price over a recent window.
    Falls back to overall weighted median, then simple median, then mean.
    """
    if df is None or df.empty:
        return float('nan')
    tmp = df.copy()
    # Ensure needed columns
    if 'price' not in tmp.columns or 'quantity' not in tmp.columns:
        return float('nan')
    # Filter recent window if date exists
    if 'date' in tmp.columns:
        try:
            tmp['date'] = pd.to_datetime(tmp['date'], errors='coerce')
            max_date = tmp['date'].max()
            if pd.notna(max_date):
                cutoff = max_date - pd.Timedelta(days=window_days)
                tmp = tmp[tmp['date'] >= cutoff]
        except Exception:
            pass
    # Drop invalid
    tmp = tmp.replace([np.inf, -np.inf], np.nan)
    tmp = tmp.dropna(subset=['price', 'quantity'])
    tmp = tmp[(tmp['price'] > 0) & (tmp['quantity'] > 0)]
    if tmp.empty:
        return float('nan')
    # Weighted median helper
    try:
        s = tmp.sort_values('price')
        weights = s['quantity'].to_numpy(dtype=float)
        values = s['price'].to_numpy(dtype=float)
        cumw = np.cumsum(weights)
        cutoff = 0.5 * weights.sum()
        idx = np.searchsorted(cumw, cutoff)
        return float(values[min(idx, len(values)-1)])
    except Exception:
        pass
    # Fallbacks
    try:
        return float(tmp['price'].median())
    except Exception:
        try:
            return float(tmp['price'].mean())
        except Exception:
            return float('nan')


