import os, json, math, time
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dca_engine import load_data, simulate

st.set_page_config(page_title="定投模拟器", page_icon="📈", layout="wide", initial_sidebar_state="expanded")

DATA_DIR = Path("D:/QQQ_simulated_trend/data")
CUSTOM_DIR = DATA_DIR / "custom"
CUSTOM_DIR.mkdir(exist_ok=True)
PRESETS_FILE = DATA_DIR / "custom_presets.json"

PRESET_MAP = {
    "🇨🇳 沪深 300": "csi300",
    "🇨🇳 科创 50": "kcb50",
    "🇺🇸 纳指 QQQ": "qqq",
    "🇺🇸 标普 500 SPY": "spy",
    "₿ BTC 比特币": "btc",
    "⟠ ETH 以太坊": "eth",
}

def load_custom_presets():
    if PRESETS_FILE.exists():
        return json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
    return {}

def save_custom_presets(data):
    PRESETS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def parse_csv_data(uploaded_file):
    """Parse uploaded CSV file, auto-detect date and price columns."""
    try:
        df = pd.read_csv(uploaded_file)
        date_col = None
        for col in df.columns:
            if col.lower() in ["date", "日期", "time", "时间", "datetime", "日期时间", "trade_date", "交易日期"]:
                date_col = col
                break
        if date_col is None:
            for col in df.columns:
                if "date" in col.lower() or "时间" in col or "日期" in col:
                    date_col = col
                    break
        if date_col is None:
            date_col = df.columns[0]
        price_col = None
        for col in df.columns:
            if col.lower() in ["close", "收盘", "收盘价", "adj close", "调整收盘价", "close_price", "价格"]:
                price_col = col
                break
        if price_col is None:
            for col in df.columns:
                if "close" in col.lower() or "收盘" in col or "价格" in col:
                    price_col = col
                    break
        if price_col is None:
            for col in reversed(df.columns):
                if pd.api.types.is_numeric_dtype(df[col]):
                    price_col = col
                    break
        if price_col is None:
            return None, "无法自动识别价格列，CSV需要包含Close/收盘列"
        result = pd.DataFrame({
            "Date": pd.to_datetime(df[date_col]),
            "Close": pd.to_numeric(df[price_col], errors="coerce")
        })
        result = result.dropna().sort_values("Date").reset_index(drop=True)
        if len(result) < 10:
            return None, f"数据太少（仅{len(result)}行），需要至少10行"
        return result, None
    except Exception as e:
        return None, f"解析失败: {str(e)}"

def try_fetch_ticker(ticker):
    """Fetch historical price data from multiple sources."""
    import time
    ticker = ticker.strip().upper()

    # Detect Chinese A-shares
    is_china = ticker.endswith(".SS") or ticker.endswith(".SZ")
    if len(ticker) <= 4 and not ticker.endswith(".SS") and not ticker.endswith(".SZ"):
        is_china = False

    if is_china:
        result = _fetch_eastmoney(ticker)
        if result is not None:
            return result
    else:
        result = _fetch_yfinance(ticker)
        if result is not None:
            return result
        result = _fetch_eastmoney(ticker)
        if result is not None:
            return result
    return None


def _fetch_eastmoney(ticker):
    """Fetch from EastMoney API for Chinese A-shares."""
    import requests as req
    import time
    code = ticker.replace(".SS","").replace(".SZ","").replace(".SH","").replace(".sz","").replace(".ss","").strip()
    if code.startswith("6") or code.startswith("9"):
        secid = "1." + code
    elif code.startswith("8") or code.startswith("4"):
        secid = "2." + code
    else:
        secid = "0." + code
    for attempt in range(3):
        try:
            url = "http://push2his.eastmoney.com/api/qt/stock/kline/get"
            params = {"secid": secid, "fields1": "f1,f2,f3,f4,f5,f6",
                      "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
                      "klt": "101", "fqt": "1", "end": "20500101", "lmt": "5000"}
            r = req.get(url, params=params, timeout=15)
            data = r.json()
            if data and "data" in data and data["data"] and "klines" in data["data"]:
                klines = data["data"]["klines"]
                records = []
                for line in klines:
                    parts = line.split(",")
                    records.append({"Date": parts[0], "Close": float(parts[2])})
                if len(records) >= 10:
                    df = pd.DataFrame(records)
                    df["Date"] = pd.to_datetime(df["Date"])
                    return df
        except:
            time.sleep(3)
    return None


def _fetch_yfinance(ticker):
    """Fetch from Yahoo Finance for US/global stocks."""
    import time
    for attempt in range(3):
        try:
            import yfinance as yf
            df = yf.download(ticker, period="10y", auto_adjust=True, progress=False)
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df_out = df[["Close"]].reset_index()
                df_out.columns = ["Date", "Close"]
                df_out["Date"] = pd.to_datetime(df_out["Date"]).dt.tz_localize(None)
                return df_out
        except:
            time.sleep(5)
    return None

@st.cache_data
def load_asset_data(csv_path):
    return load_data(csv_path)

def run_simulation(csv_path, amount, frequency, start_date, end_date, day):
    """Always recompute - only data loading is cached."""
    df = load_asset_data(csv_path)
    return simulate(df, amount, frequency, start_date, end_date, day)

def make_params_key(asset_key, amount, freq, start, end, day):
    return f"{asset_key}|{amount}|{freq}|{start}|{end}|{day}"

# Load saved custom presets into PRESET_MAP
for ticker, name in load_custom_presets().items():
    fname = f"custom_{ticker}.csv"
    if (CUSTOM_DIR / fname).exists():
        PRESET_MAP[f"⭐ {name}"] = ticker

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 📊 定投参数")
    mode = st.radio("标的来源", ["🔥 热门标的", "🔧 自定义", "⭐ 已收藏"], index=0, horizontal=True, label_visibility="collapsed")
    current_asset_key = None
    current_csv_path = None
    sel_name = ""

    if mode == "🔥 热门标的":
        preset_names = list(PRESET_MAP.keys())
        def_idx = preset_names.index("🇺🇸 纳指 QQQ") if "🇺🇸 纳指 QQQ" in preset_names else 0
        sel_name = st.selectbox("选择标的", preset_names, index=def_idx, label_visibility="collapsed")
        current_asset_key = PRESET_MAP[sel_name]
        current_csv_path = str(DATA_DIR / f"{current_asset_key}.csv")

    elif mode == "🔧 自定义":
        custom_ticker = st.text_input("输入股票/ETF代码", placeholder="例: 600519.SS, AAPL", label_visibility="collapsed").strip().upper()
        col_a, col_b = st.columns([1, 1])
        with col_a:
            fetch_btn = st.button("📥 获取数据", use_container_width=True, type="primary")
        with col_b:
            has_custom = "custom_data" in st.session_state
            save_btn = st.button("⭐ 收藏", use_container_width=True, disabled=(not has_custom))

        if fetch_btn and custom_ticker:
            with st.spinner(f"正在获取 {custom_ticker} (可能需要10-30秒)..."):
                fetched = try_fetch_ticker(custom_ticker)
                if fetched is not None:
                    st.session_state["custom_data"] = fetched
                    st.session_state["custom_ticker"] = custom_ticker
                    st.success(f"✅ {custom_ticker} 获取成功 ({len(fetched)} 行数据)")
                    st.rerun()
                else:
                    st.error("❌ 获取失败。可尝试下方 CSV 上传")

        if save_btn:
            ticker = st.session_state["custom_ticker"]
            presets = load_custom_presets()
            if ticker not in presets:
                presets[ticker] = ticker
                save_custom_presets(presets)
                fname = f"custom_{ticker}.csv"
                st.session_state["custom_data"].to_csv(str(CUSTOM_DIR / fname), index=False)
                st.success(f"✅ {ticker} 已加入收藏")
                st.rerun()
            else:
                st.info(f"ℹ️ {ticker} 已在收藏中")

        st.markdown("---")
        st.markdown("**或上传CSV文件**（支持任意格式，需含价格列）")
        uploaded_file = st.file_uploader("选择CSV", type=["csv","txt"], label_visibility="collapsed")
        if uploaded_file is not None:
            parsed, err = parse_csv_data(uploaded_file)
            if parsed is not None:
                st.session_state["custom_data"] = parsed
                st.session_state["custom_ticker"] = "csv_" + uploaded_file.name.replace(".","_")
                st.success("CSV解析成功 %d 行" % len(parsed))
                st.rerun()
            else:
                st.error("解析失败: " + str(err))

        if "custom_data" in st.session_state:
            current_asset_key = f"custom_{st.session_state['custom_ticker']}"
            fname = f"{current_asset_key}.csv"
            temp_path = CUSTOM_DIR / fname
            if not temp_path.exists():
                st.session_state["custom_data"].to_csv(str(temp_path), index=False)
            current_csv_path = str(temp_path)

    else:
        custom_presets = load_custom_presets()
        if custom_presets:
            fav_list = list(custom_presets.keys())
            sel_fav = st.selectbox("已收藏的代码", fav_list, label_visibility="collapsed")
            if st.button("🗑 移除此收藏", use_container_width=True):
                custom_presets.pop(sel_fav)
                save_custom_presets(custom_presets)
                fname = f"custom_{sel_fav}.csv"
                p = CUSTOM_DIR / fname
                if p.exists():
                    p.unlink()
                st.rerun()
            current_asset_key = f"custom_{sel_fav}"
            fname = f"{current_asset_key}.csv"
            csv_p = CUSTOM_DIR / fname
            if csv_p.exists():
                current_csv_path = str(csv_p)
        else:
            st.info("暂无收藏，在「自定义」中获取数据后可用")

    if current_asset_key is None or current_csv_path is None:
        st.warning("请先选择或获取一个标的")
        st.stop()

    df_asset_all = load_asset_data(current_csv_path)
    dmn, dmx = df_asset_all["Date"].min(), df_asset_all["Date"].max()
    st.caption(f"📅 数据: {dmn.strftime('%Y-%m-%d')} ~ {dmx.strftime('%Y-%m-%d')}")
    st.markdown("---")

    amount = st.number_input("每期投入金额", min_value=1.0, value=1000.0, step=100.0, format="%.0f")
    freq_map = {"每日": "daily", "每周": "weekly", "每月": "monthly", "每季": "quarterly"}
    freq_label = st.selectbox("定投频率", list(freq_map.keys()), index=2)
    frequency = freq_map[freq_label]

    if frequency == "weekly":
        wdays = ["周一", "周二", "周三", "周四", "周五"]
        day_val = wdays.index(st.selectbox("定投日", wdays, index=0))
    elif frequency == "daily":
        day_val = 0
    else:
        day_val = st.number_input("每月/每季的第几天", min_value=1, max_value=28, value=1)

    st.markdown("**起止日期**")
    cd1, cd2 = st.columns(2)
    with cd1:
        start_date = st.date_input("开始", value=pd.Timestamp("2020-01-01"), min_value=dmn, max_value=dmx, label_visibility="collapsed")
    with cd2:
        end_date = st.date_input("结束", value=pd.Timestamp("2025-12-31"), min_value=start_date, max_value=dmx, label_visibility="collapsed")

# ---- Auto-run simulation ----
params_key = make_params_key(current_asset_key, amount, frequency, str(start_date), str(end_date), day_val)
result = run_simulation(current_csv_path, amount, frequency, str(start_date), str(end_date), day_val)

if "error" in result:
    st.error(result["error"]); st.stop()

schedule_df = result["schedule"]
total_invested = result["total_invested"]
current_value = result["current_value"]
total_return = result["total_return"]
return_pct = result["return_pct"]
annualized = result["annualized_return"] * 100
max_dd = result["max_drawdown"]

# ---------- Main title ----------
st.markdown("<h1 style='margin-bottom:4px'>📈 定投模拟器</h1>", unsafe_allow_html=True)
label = f"<b>{sel_name}</b>" if mode == "🔥 热门标的" else f"<b>{current_asset_key}</b>"
st.markdown(f"<p style='color:#999;margin-top:0'>DCA Simulator | {label}</p>", unsafe_allow_html=True)

# Debug info
st.caption(f"参数: {params_key} | 总投入: {total_invested:,.0f} | 定投数: {len(schedule_df)}")

# ---------- Metrics ----------
st.markdown("""<style>
.mcard{background:#0e1117;border:1px solid #2a2a2a;border-radius:10px;padding:14px 10px;text-align:center}
.mcard .lbl{font-size:12px;color:#888;margin-bottom:4px}
.mcard .val{font-size:20px;font-weight:700}
.mcard .dlt{font-size:13px}
</style>""", unsafe_allow_html=True)

cols = st.columns(5)
cards = [
    ("总投资", f"¥{total_invested:,.0f}"),
    ("当前市值", f"¥{current_value:,.0f}"),
    ("总收益", f"¥{total_return:+,.0f}", f"{return_pct:+.2f}%", "#00c853" if total_return >= 0 else "#ff1744"),
    ("年化收益率", f"{annualized:+.2f}%", "", "#00c853" if annualized >= 0 else "#ff1744"),
    ("最大回撤", f"-{max_dd:.2f}%"),
]
for i, c in enumerate(cards):
    with cols[i]:
        lbl, val = c[0], c[1]
        if len(c) == 4:
            dlt, clr = c[2], c[3]
            st.markdown(f"<div class='mcard'><div class='lbl'>{lbl}</div><div class='val' style='color:{clr}'>{val}</div>{'<div class=\"dlt\">'+dlt+'</div>' if dlt else ''}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='mcard'><div class='lbl'>{lbl}</div><div class='val'>{val}</div></div>", unsafe_allow_html=True)

# ---------- Dynamic chart ----------
st.markdown("---")
max_idx = len(schedule_df) - 1
if max_idx > 0:
    pct = st.slider("⏳ 拖动时间轴查看定投过程", 0, 100, 100, 1, format="%d%%")
    cut = max(1, int(max_idx * pct / 100))
else:
    cut = max_idx

sp = schedule_df.iloc[:cut + 1].copy()
inv_p = sp["total_invested"].iloc[-1] if not sp.empty else 0
val_p = sp["current_value"].iloc[-1] if not sp.empty else 0

df_f = df_asset_all[(df_asset_all["Date"] >= pd.Timestamp(start_date)) & (df_asset_all["Date"] <= pd.Timestamp(end_date))]

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.7, 0.3])
fig.add_trace(go.Scatter(x=df_f["Date"], y=df_f["Close"], mode="lines", name="价格",
    line=dict(color="#2979FF", width=2), fill="tozeroy", fillcolor="rgba(41,121,255,0.06)"), row=1, col=1)
fig.add_trace(go.Scatter(x=sp["date"], y=sp["cost_basis"], mode="lines", name="成本均价",
    line=dict(color="#FF6D00", width=2, dash="dash")), row=1, col=1)
fig.add_trace(go.Scatter(x=sp["date"], y=sp["price"], mode="markers", name="定投买入点",
    marker=dict(symbol="circle", size=5, color="#00E676", line=dict(width=1, color="white"))), row=1, col=1)
fig.add_trace(go.Scatter(x=sp["date"], y=sp["current_value"], mode="lines", name="持仓市值",
    line=dict(color="#7C4DFF", width=2), fill="tozeroy", fillcolor="rgba(124,77,255,0.08)"), row=2, col=1)
fig.add_hline(y=inv_p, line_dash="dot", line_color="#888", line_width=1, annotation_text=f"投入 ¥{inv_p:,.0f}", row=2, col=1)

fig.update_layout(height=480, hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=10, r=10, t=30, b=10),
    paper_bgcolor="#0e1117", plot_bgcolor="#0e1117", font=dict(color="#ccc"),
    xaxis=dict(gridcolor="#222"), yaxis=dict(gridcolor="#222"),
    xaxis2=dict(gridcolor="#222"), yaxis2=dict(gridcolor="#222"))
st.plotly_chart(fig, use_container_width=True)

ci1, ci2, ci3 = st.columns(3)
n_done = cut + 1
ret_p = (val_p - inv_p) / inv_p * 100 if inv_p > 0 else 0
ci1.info(f"📊 已进行 **{n_done}** 次定投")
ci2.info(f"💰 累计投入 **¥{inv_p:,.0f}**")
ci3.info(f"📈 阶段收益率 **{ret_p:+.2f}%**")

# ---------- Detail ----------
st.markdown("---")
st.subheader("📋 定投明细")
if not sp.empty:
    disp = sp.copy()
    disp["date"] = disp["date"].dt.strftime("%Y-%m-%d")
    disp = disp.rename(columns={"date": "日期","price": "单价","amount": "投入","shares_bought": "份额","total_shares": "累计份额","total_invested": "累计投入","cost_basis": "均价","current_value": "市值"})
    for c in ["单价","均价"]: disp[c] = disp[c].map(lambda x: f"{x:.2f}")
    for c in ["份额","累计份额"]: disp[c] = disp[c].map(lambda x: f"{x:.4f}")
    for c in ["投入","累计投入","市值"]: disp[c] = disp[c].map(lambda x: f"{x:,.0f}")
    st.dataframe(disp, use_container_width=True, hide_index=True, height=350)
else:
    st.info("暂无定投记录")

st.markdown("---")
st.caption("⚠️ 本工具仅供学习参考，不构成投资建议。模拟数据不代表真实走势。")
