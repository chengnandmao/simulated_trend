"""Dollar-Cost Averaging (DCA) simulation engine."""
import math
from datetime import datetime

import numpy as np
import pandas as pd


def load_data(csv_path: str) -> pd.DataFrame:
    """Load price data from CSV, ensure Date column is datetime and sorted."""
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def calc_xirr(amounts: pd.Series, dates: pd.Series) -> float:
    """Calculate XIRR using bisection method followed by Newton refinement."""
    if len(amounts) < 2:
        return 0.0

    amounts = np.array(amounts, dtype=np.float64)
    dates_dt = pd.to_datetime(dates)
    first_date = dates_dt.iloc[0]
    years = np.array([(d - first_date).days / 365.0 for d in dates_dt], dtype=np.float64)

    def npv(rate):
        """NPV of cash flows at given rate."""
        return np.sum(amounts * np.exp(-rate * years))

    def npv_deriv(rate):
        """Derivative of NPV w.r.t rate."""
        return -np.sum(amounts * years * np.exp(-rate * years))

    # Check for sign change in reasonable range [-0.8, 2.0]
    lo, hi = -0.80, 2.00
    npv_lo, npv_hi = npv(lo), npv(hi)

    # If no sign change, return approximate CAGR
    if npv_lo * npv_hi > 0:
        return _approx_cagr(years, amounts)

    # Bisection to get close, then Newton refinement
    for _ in range(100):
        mid = (lo + hi) / 2
        npv_mid = npv(mid)
        if abs(npv_mid) < 1e-10:
            return mid
        if npv_mid * npv_lo > 0:
            lo = mid
            npv_lo = npv_mid
        else:
            hi = mid
            npv_hi = npv_mid
        if hi - lo < 1e-12:
            break

    rate = (lo + hi) / 2
    # Newton refinement
    for _ in range(20):
        f = npv(rate)
        if abs(f) < 1e-10:
            break
        df = npv_deriv(rate)
        if df == 0:
            break
        rate -= f / df

    return rate


def _approx_cagr(years: np.ndarray, amounts: np.ndarray) -> float:
    """Approximate CAGR when XIRR fails to converge."""
    total_in = -sum(a for a in amounts if a < 0)
    final_val = sum(a for a in amounts if a > 0)
    if total_in <= 0 or final_val <= 0:
        return 0.0
    avg_years = float(np.mean(years[amounts < 0]))
    total_years = float(years[-1])
    if total_years < 1/365:
        return 0.0
    return (final_val / total_in) ** (1.0 / total_years) - 1.0


def simulate(
    df: pd.DataFrame,
    amount_per_period: float,
    frequency: str,
    start_date: str,
    end_date: str,
    day_of_period: int = 1,
) -> dict:
    """Run a DCA simulation.

    Parameters
    ----------
    df : DataFrame with 'Date' and 'Close' columns.
    amount_per_period : How much to invest each period.
    frequency : 'daily', 'weekly', 'monthly', 'quarterly'.
    start_date, end_date : date range for the simulation.
    day_of_period : day of month (1-28) or day of week (0=Mon..6=Sun).

    Returns
    -------
    dict with keys:
        schedule : DataFrame of all investment events
        total_invested : sum of all investments
        total_shares : cumulative shares owned
        current_value : current portfolio value
        total_return : current_value - total_invested
        return_pct : total_return / total_invested
        annualized_return : XIRR
        max_drawdown : peak-to-trough decline
        summary_df : single-row DataFrame for display
    """
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    # Filter price data to the simulation range
    mask = (df["Date"] >= start) & (df["Date"] <= end)
    prices = df.loc[mask].copy()
    if prices.empty:
        return {"error": "No price data in the selected date range."}

    # Generate investment dates based on frequency
    invest_dates = _generate_invest_dates(
        start, end, frequency, day_of_period, prices
    )
    if not invest_dates:
        return {"error": "Could not generate any investment dates. Check parameters."}

    # Simulate DCA
    schedule = []
    total_shares = 0.0
    total_invested = 0.0

    for inv_date in invest_dates:
        # Find the closest available price on or after the investment date
        price_row = prices.loc[prices["Date"] >= inv_date]
        if price_row.empty:
            continue
        price = price_row.iloc[0]["Close"]
        shares_bought = amount_per_period / price
        total_shares += shares_bought
        total_invested += amount_per_period
        cost_basis = total_invested / total_shares if total_shares > 0 else 0

        # Current value at this point in time
        current_val = total_shares * price

        schedule.append(
            {
                "date": inv_date,
                "price": price,
                "amount": amount_per_period,
                "shares_bought": shares_bought,
                "total_shares": total_shares,
                "total_invested": total_invested,
                "cost_basis": cost_basis,
                "current_value": current_val,
            }
        )

    schedule_df = pd.DataFrame(schedule)

    # Calculate final results using the latest price in the range
    latest_price = prices.iloc[-1]["Close"]
    current_value = total_shares * latest_price
    total_return = current_value - total_invested
    return_pct = (total_return / total_invested * 100) if total_invested > 0 else 0.0

    # XIRR calculation
    cash_flows = [-amount_per_period] * len(invest_dates)
    cash_flow_dates = [d.strftime("%Y-%m-%d") for d in invest_dates]
    cash_flows.append(current_value)
    cash_flow_dates.append(prices.iloc[-1]["Date"].strftime("%Y-%m-%d"))
    annualized_return = calc_xirr(
        pd.Series(cash_flows), pd.Series(pd.to_datetime(cash_flow_dates))
    )

    # Max drawdown on the portfolio value over time
    max_dd = _calc_max_drawdown(schedule_df)

    # Days held
    days_held = (end - start).days
    years_held = max(days_held / 365.25, 1 / 365.25)

    # Simple annualized return (for reference, not XIRR)
    if total_invested > 0 and current_value > 0:
        simple_annualized = (math.pow(current_value / total_invested, 1 / years_held) - 1) * 100
    else:
        simple_annualized = 0.0

    summary_df = pd.DataFrame(
        [
            {
                "总投资": f"{total_invested:,.2f}",
                "当前市值": f"{current_value:,.2f}",
                "总收益": f"{total_return:+,.2f}",
                "收益率": f"{return_pct:+.2f}%",
                "年化收益率": f"{annualized_return * 100:+.2f}%",
                "简单年化": f"{simple_annualized:+.2f}%",
                "最大回撤": f"{max_dd:.2f}%",
                "定投次数": len(invest_dates),
                "持有天数": days_held,
                "最新单价": f"{latest_price:.2f}",
                "成本均价": f"{total_invested / total_shares:.2f}" if total_shares > 0 else "N/A",
            }
        ]
    )

    return {
        "schedule": schedule_df,
        "total_invested": total_invested,
        "total_shares": total_shares,
        "current_value": current_value,
        "total_return": total_return,
        "return_pct": return_pct,
        "annualized_return": annualized_return,
        "max_drawdown": max_dd,
        "summary_df": summary_df,
    }


def _generate_invest_dates(
    start: pd.Timestamp,
    end: pd.Timestamp,
    frequency: str,
    day_of_period: int,
    prices: pd.DataFrame,
) -> list:
    """Generate investment dates based on frequency."""
    invest_dates = []

    if frequency == "daily":
        dates = pd.bdate_range(start, end)
        invest_dates = dates.tolist()
    elif frequency == "weekly":
        weekday = min(day_of_period, 4)
        wd_names = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]
        dates = pd.date_range(start, end, freq=f"W-{wd_names[weekday]}")
        invest_dates = [d for d in dates if any(prices["Date"] >= d)]
    elif frequency == "monthly":
        day = max(1, min(day_of_period, 28))
        months = pd.date_range(start.replace(day=1), end, freq="MS")
        for m in months:
            d = m.replace(day=day) if day <= m.days_in_month else m.replace(day=m.days_in_month)
            if d < start:
                continue
            invest_dates.append(d)
    elif frequency == "quarterly":
        day = max(1, min(day_of_period, 28))
        quarters = pd.date_range(start.replace(day=1), end, freq="QS")
        for q in quarters:
            d = q.replace(day=day) if day <= q.days_in_month else q.replace(day=q.days_in_month)
            if d < start:
                continue
            invest_dates.append(d)

    invest_dates = sorted(set(invest_dates))
    invest_dates = [d for d in invest_dates if start <= d <= end]
    return invest_dates  # 无上限


def _calc_max_drawdown(schedule_df: pd.DataFrame) -> float:
    """Calculate maximum drawdown from the portfolio value series."""
    if schedule_df.empty:
        return 0.0
    vals = schedule_df["current_value"].values
    if len(vals) < 2:
        return 0.0
    peak = np.maximum.accumulate(vals)
    drawdown = (vals - peak) / peak * 100
    return float(abs(drawdown.min()))
