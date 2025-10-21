# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from io import StringIO

st.set_page_config(page_title="Portfolio Analytics", layout="wide")

st.title("Portfolio Analysis Dashboard (Streamlit)")
st.markdown("Upload a CSV with at least `Date` and `close` columns. Date format: YYYY-MM-DD recommended.")

# File uploader
uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])

def preprocess(df):
    # Normalize column names
    df = df.rename(columns={c: c.strip() for c in df.columns})
    # Try common variants for date and close
    possible_date_cols = [c for c in df.columns if c.lower() in ("date", "timestamp", "time")]
    possible_close_cols = [c for c in df.columns if c.lower() in ("close", "close_price", "adjclose", "adjusted_close", "close_price_inr")]

    if not possible_date_cols:
        raise ValueError("CSV doesn't contain a 'Date' column. Found: " + ", ".join(df.columns))
    if not possible_close_cols:
        raise ValueError("CSV doesn't contain a 'close' column. Found: " + ", ".join(df.columns))

    date_col = possible_date_cols[0]
    close_col = possible_close_cols[0]

    # Parse date
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col, close_col]).copy()
    df = df.sort_values(by=date_col).reset_index(drop=True)
    # Ensure numeric close
    df['close'] = pd.to_numeric(df[close_col], errors='coerce')
    df = df.dropna(subset=['close']).reset_index(drop=True)
    # Keep only useful cols
    df = df[[date_col, 'close']].rename(columns={date_col: 'Date'})
    return df

def calculate_metrics(df, risk_free_rate_ann=0.02, benchmark_return_ann=0.05, beta_assumed=1.05):
    """
    - returns are daily arithmetic returns based on consecutive close prices.
    - avgReturn is annualized percentage return estimate (if daily data detected).
      We'll detect frequency and annualize accordingly. If frequency unclear, use simple percent over period.
    """
    closes = df['close'].values.astype(float)
    dates = pd.to_datetime(df['Date'])
    n = len(closes)
    if n < 2:
        raise ValueError("Not enough data rows (need at least 2).")

    # Calculate simple returns
    simple_returns = (closes[1:] - closes[:-1]) / closes[:-1]  # array of length n-1

    # Estimate sampling frequency: average days between observations
    avg_days = np.mean(np.diff(dates).astype('timedelta64[D]').astype(float))
    if np.isnan(avg_days) or avg_days <= 0:
        # fallback: treat as single-period
        periods_per_year = None
    else:
        # if daily (~1), assume trading days ~252
        if avg_days <= 1.5:
            periods_per_year = 252
        elif avg_days <= 8:
            # weekly-ish
            periods_per_year = 52
        elif avg_days <= 31:
            # monthly-ish
            periods_per_year = 12
        else:
            periods_per_year = None

    # Compute mean and std of simple returns (period-level)
    mean_period_return = np.mean(simple_returns)
    std_period_return = np.std(simple_returns, ddof=0)

    # Annualize if periods_per_year known
    if periods_per_year:
        avg_return_ann = mean_period_return * periods_per_year * 100.0  # in %
        risk_ann = std_period_return * np.sqrt(periods_per_year) * 100.0  # in %
    else:
        # Provide total return across sample as fallback
        total_return = (closes[-1] - closes[0]) / closes[0]
        avg_return_ann = (total_return * 100.0)  # percent over sample
        # risk as sample std of returns (percent)
        risk_ann = std_period_return * 100.0

    # Sharpe ratio = (avg_return_ann% - rf%) / risk_ann%
    # since avg_return_ann and risk_ann are in percent, normalize appropriately
    rf_percent = risk_free_rate_ann * 100.0
    sharpe = (avg_return_ann - rf_percent) / risk_ann if risk_ann != 0 else np.nan

    beta = beta_assumed
    # Treynor = (avg_return_ann% - rf%) / beta
    treynor = (avg_return_ann - rf_percent) / beta if beta != 0 else np.nan

    # Alpha (simplified) = avg_return_ann - (rf + beta * (benchmark_return_ann - rf))
    alpha = avg_return_ann - ((risk_free_rate_ann * 100.0) + beta * ((benchmark_return_ann - risk_free_rate_ann) * 100.0))

    # Total return over sample in %
    total_return_pct = ((closes[-1] - closes[0]) / closes[0]) * 100.0

    metrics = {
        "avg_return_ann_pct": avg_return_ann,
        "risk_ann_pct": risk_ann,
        "sharpe": sharpe,
        "treynor": treynor,
        "alpha_pct": alpha,
        "beta": beta,
        "total_return_pct": total_return_pct,
        "n_obs": n,
        "periods_per_year": periods_per_year
    }
    return metrics, simple_returns

# Main flow
if uploaded_file is not None:
    try:
        raw = pd.read_csv(uploaded_file)
        df = preprocess(raw)
    except Exception as e:
        st.error(f"Error reading CSV: {e}")
        st.stop()

    st.success(f"Loaded {len(df)} rows. Date range: {df['Date'].min().date()} — {df['Date'].max().date()}")
    # Show sample
    with st.expander("Preview data (first 10 rows)"):
        st.dataframe(df.head(10))

    # Parameters
    st.sidebar.header("Settings")
    rf = st.sidebar.number_input("Risk-free rate (annual, decimal)", value=0.02, format="%.4f")
    benchmark = st.sidebar.number_input("Benchmark expected return (annual, decimal)", value=0.05, format="%.4f")
    beta_in = st.sidebar.number_input("Assumed Beta", value=1.05, format="%.2f")

    # Compute
    try:
        metrics, simple_returns = calculate_metrics(df, risk_free_rate_ann=rf, benchmark_return_ann=benchmark, beta_assumed=beta_in)
    except Exception as e:
        st.error(f"Metrics calculation error: {e}")
        st.stop()

    # Display key stats (three columns)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Average Return (ann, %)", f"{metrics['avg_return_ann_pct']:.2f}")
        st.metric("Risk (ann stdev, %)", f"{metrics['risk_ann_pct']:.2f}")
    with col2:
        st.metric("Total Return (sample, %)", f"{metrics['total_return_pct']:.2f}")
        st.metric("Observations", metrics['n_obs'])
    with col3:
        st.metric("Sharpe Ratio", f"{metrics['sharpe']:.2f}" if not np.isnan(metrics['sharpe']) else "N/A")
        st.metric("Alpha (ann, %)", f"{metrics['alpha_pct']:.2f}")

    # Suggestions
    suggestions = []
    if metrics['avg_return_ann_pct'] > metrics['risk_ann_pct']:
        suggestions.append("Stock has average returns higher than annualized volatility — suitable for medium-term holding.")
    else:
        suggestions.append("Volatility is higher than average returns — consider reducing exposure or diversify.")

    if metrics['sharpe'] > 1:
        suggestions.append("Strong risk-adjusted performance (Sharpe > 1).")
    elif metrics['sharpe'] > 0.5:
        suggestions.append("Moderate Sharpe ratio — improvements possible with diversification.")
    else:
        suggestions.append("Low Sharpe ratio — consider risk controls or alternative assets.")

    if metrics['alpha_pct'] > 0:
        suggestions.append("Positive alpha — outperforming benchmark on a risk-adjusted basis (per simplified calc).")
    else:
        suggestions.append("Negative alpha — underperforming vs benchmark expectations.")

    st.subheader("Suggestions")
    for s in suggestions:
        st.write("- " + s)

    # Charts
    st.subheader("Interactive Charts")
    # Price trend
    fig_price = px.line(df, x='Date', y='close', title="Closing Price", markers=True)
    fig_price.update_layout(yaxis_title="Price (₹ or currency as per CSV)")
    # Returns histogram
    # Build a DataFrame for returns with date aligned to second date
    returns_df = pd.DataFrame({
        "Date": df['Date'].iloc[1:].reset_index(drop=True),
        "return": simple_returns
    })
    fig_hist = px.histogram(returns_df, x='return', nbins=50, title="Distribution of Period Returns")
    fig_hist.update_layout(xaxis_title="Simple Return (period)")

    # Returns vs Risk pie (using avg return and risk)
    fig_pie = go.Figure(data=[go.Pie(labels=["Avg Return (ann %)","Risk (ann %)"],
                                     values=[max(metrics['avg_return_ann_pct'], 0.0001), max(metrics['risk_ann_pct'], 0.0001)],
                                     hole=0.4)])
    fig_pie.update_layout(title_text="Avg Return vs Risk (annualized %)")

    # Layout charts in two columns
    c1, c2 = st.columns([2,1])
    with c1:
        st.plotly_chart(fig_price, use_container_width=True)
        st.plotly_chart(fig_hist, use_container_width=True)
    with c2:
        st.plotly_chart(fig_pie, use_container_width=True)
        st.write("Key Ratios")
        st.table(pd.DataFrame({
            "Metric": ["Sharpe", "Treynor", "Alpha (%)", "Beta", "Annualized Return (%)", "Annualized Risk (%)"],
            "Value": [f"{metrics['sharpe']:.3f}", f"{metrics['treynor']:.3f}", f"{metrics['alpha_pct']:.3f}", f"{metrics['beta']:.2f}", f"{metrics['avg_return_ann_pct']:.3f}", f"{metrics['risk_ann_pct']:.3f}"]
        }))

    # Downloadable report (simple CSV of metrics)
    report_df = pd.DataFrame({
        "metric": ["avg_return_ann_pct", "risk_ann_pct", "sharpe", "treynor", "alpha_pct", "beta", "total_return_pct", "n_obs", "periods_per_year"],
        "value": [metrics['avg_return_ann_pct'], metrics['risk_ann_pct'], metrics['sharpe'], metrics['treynor'], metrics['alpha_pct'], metrics['beta'], metrics['total_return_pct'], metrics['n_obs'], metrics['periods_per_year']]
    })
    csv_buffer = StringIO()
    report_df.to_csv(csv_buffer, index=False)
    st.download_button("Download metrics CSV", csv_buffer.getvalue(), file_name="portfolio_metrics.csv", mime="text/csv")

else:
    st.info("Upload a stock CSV file to begin. Example CSV name used in React: Quote-Equity-BAJAJ-AUTO-EQ-17-06-2025-to-17-09-2025.csv")
