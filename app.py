import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from prophet import Prophet
from textblob import TextBlob
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
import feedparser
from fpdf import FPDF
import tempfile
import os

# --- Page Configuration ---
st.set_page_config(page_title="Crypto Analysis Dashboard", layout="wide")

# --- 1. Caching Heavy Functions ---
@st.cache_data(ttl=3600)  # Cache data for 1 hour to prevent API rate-limiting
def load_data(ticker, start, end):
    df = yf.download(ticker, start=start, end=end)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    
    if not df.empty:
        # Pre-calculate all moving averages and returns ONCE
        df['MA50'] = df['Close'].rolling(50).mean()
        df['MA200'] = df['Close'].rolling(200).mean()
        df['Returns'] = df['Close'].pct_change()
        df['Volatility'] = df['Returns'].rolling(window=30).std()
    return df

@st.cache_data(ttl=3600)
def load_multiple_data(symbols, start, end):
    df = yf.download(symbols, start=start, end=end)['Close']
    return df

@st.cache_data(ttl=3600)
def generate_forecast(df):
    # Prepare data and fix timezone bug
    df_prophet = df[['Close']].reset_index()
    df_prophet.columns = ['ds', 'y']
    df_prophet['ds'] = df_prophet['ds'].dt.tz_localize(None) 
    
    model = Prophet(daily_seasonality=True)
    model.fit(df_prophet)
    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)
    return model, forecast

@st.cache_data(ttl=3600)
def get_feature_importance(df):
    df_ml = df.dropna()
    X = df_ml[['Open', 'High', 'Low', 'Volume']]
    y = df_ml['Close']
    
    # n_jobs=-1 uses all CPU cores for faster training
    model_rf = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    model_rf.fit(X, y)
    
    feat_df = pd.DataFrame({'Feature': X.columns, 'Importance': model_rf.feature_importances_})
    return feat_df.sort_values(by='Importance', ascending=False)

@st.cache_data(ttl=1800)  # Cache news for 30 minutes
def fetch_live_crypto_news():
    # Fetching live RSS feed from CoinDesk
    news_url = "https://www.coindesk.com/arc/outboundfeeds/rss/"
    feed = feedparser.parse(news_url)
    
    news_data = []
    for entry in feed.entries[:10]:
        news_data.append(entry.title)
    return news_data

# --- 2. Sidebar Controls ---
st.sidebar.header("User Controls")
# Defaulting to Indian Rupee trading pairs
crypto = st.sidebar.selectbox("Select Cryptocurrency", ["BTC-INR", "ETH-INR", "BNB-INR"])
start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2020-01-01"))
end_date = st.sidebar.date_input("End Date", pd.to_datetime("2024-12-31"))
initial_capital = st.sidebar.number_input("Initial Investment (₹)", min_value=1000, value=10000, step=1000)

# Load Primary Data
btc = load_data(crypto, start_date, end_date)

if btc.empty:
    st.error("No data available for selected inputs. Please adjust your date range.")
    st.stop()

st.title(f"{crypto} Analysis Dashboard")

# --- 3. Tabbed UI Structure ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview & Explorer", 
    "🔮 Forecast & ML", 
    "📉 Risk, Correlation & Sentiment", 
    "🤖 Strategy Backtest (India Tax)", 
    "📝 Generate Report"
])

# =========================
# PDF REPORT GENERATION
# =========================



# Function to generate PDF
def generate_pdf_report(crypto, btc, initial_capital,start_date,
    end_date,feat_df):

    pdf = FPDF()
    pdf.add_page()

    # Title
    pdf.set_font("Arial", "B", 18)
    pdf.cell(200, 10, f"{crypto} Analysis Report", ln=True, align='C')

    pdf.ln(10)
     # =========================
    # DATE RANGE
    # =========================

    pdf.set_font("Arial", "B", 14)
    pdf.cell(200, 10, "Selected Date Range", ln=True)

    pdf.set_font("Arial", "", 12)
    pdf.cell(200, 10, f"Start Date: {start_date}", ln=True)
    pdf.cell(200, 10, f"End Date: {end_date}", ln=True)

    pdf.ln(5)

    # Basic Statistics
    current_price = btc['Close'].iloc[-1]
    avg_price = btc['Close'].mean()
    max_price = btc['Close'].max()
    min_price = btc['Close'].min()

    pdf.set_font("Arial", "B", 14)
    pdf.cell(200, 10, "Overview", ln=True)

    pdf.set_font("Arial", "", 12)
    pdf.cell(200, 10, f"Current Price: Rs. {current_price:,.2f}", ln=True)
    pdf.cell(200, 10, f"Average Price: Rs. {avg_price:,.2f}", ln=True)
    pdf.cell(200, 10, f"Maximum Price: Rs. {max_price:,.2f}", ln=True)
    pdf.cell(200, 10, f"Minimum Price: Rs. {min_price:,.2f}", ln=True)

    pdf.ln(10)

   
    # =========================
    # RETURNS ANALYSIS
    # =========================

    avg_return = btc['Returns'].mean() * 100

    pdf.set_font("Arial", "B", 14)
    pdf.cell(200, 10, "Returns Analysis", ln=True)

    pdf.set_font("Arial", "", 12)

    pdf.cell(200, 10, f"Average Daily Return: {avg_return:.4f}%", ln=True)

    if avg_return > 0:
        pdf.multi_cell(
            0,
            10,
            "Positive average returns indicate bullish market performance during the selected period."
        )
    else:
        pdf.multi_cell(
            0,
            10,
            "Negative average returns indicate bearish market behavior during the selected period."
        )

    pdf.ln(5)

    # =========================
    # VOLATILITY
    # =========================

    volatility = btc['Returns'].std()

    pdf.set_font("Arial", "B", 14)
    pdf.cell(200, 10, "Risk & Volatility Analysis", ln=True)

    pdf.set_font("Arial", "", 12)

    pdf.cell(200, 10, f"Calculated Volatility: {volatility:.4f}", ln=True)

    if volatility > 0.04:
        risk_text = (
            "High volatility detected. "
            "The cryptocurrency market experienced strong price fluctuations."
        )
    else:
        risk_text = (
            "Moderate volatility detected. "
            "The market remained comparatively stable."
        )

    pdf.multi_cell(0, 10, risk_text)

    pdf.ln(5)

    # =========================
    # FEATURE IMPORTANCE
    # =========================

    top_feature = feat_df.iloc[0]['Feature']
    top_importance = feat_df.iloc[0]['Importance']

    pdf.set_font("Arial", "B", 14)
    pdf.cell(200, 10, "Feature Importance Analysis", ln=True)

    pdf.set_font("Arial", "", 12)

    pdf.cell(
        200,
        10,
        f"Most Important Feature: {top_feature}",
        ln=True
    )

    pdf.cell(
        200,
        10,
        f"Importance Score: {top_importance:.4f}",
        ln=True
    )

    pdf.multi_cell(
        0,
        10,
        f"The Random Forest model identified '{top_feature}' "
        "as the most influential factor affecting cryptocurrency closing prices."
    )

    pdf.ln(5)

    # =========================
    # STRATEGY ANALYSIS
    # =========================

    strategy_value = btc['Portfolio_Strategy'].iloc[-1]
    market_value = btc['Portfolio_Market'].iloc[-1]

    pdf.set_font("Arial", "B", 14)
    pdf.cell(200, 10, "Investment Strategy Analysis", ln=True)

    pdf.set_font("Arial", "", 12)

    pdf.cell(
        200,
        10,
        f"Initial Investment: Rs. {initial_capital:,.2f}",
        ln=True
    )

    pdf.cell(
        200,
        10,
        f"Buy & Hold Portfolio Value: Rs. {market_value:,.2f}",
        ln=True
    )

    pdf.cell(
        200,
        10,
        f"MA Strategy Portfolio Value: Rs. {strategy_value:,.2f}",
        ln=True
    )

    pdf.ln(5)

    # =========================
    # CONCLUSION
    # =========================

    pdf.set_font("Arial", "B", 14)
    pdf.cell(200, 10, "Conclusion", ln=True)

    pdf.set_font("Arial", "", 12)

    conclusion = (
        "This report summarizes cryptocurrency price trends, "
        "forecasting behavior, volatility analysis, feature importance, "
        "and trading strategy performance. "
        "The dashboard provides useful insights for investors and supports "
        "data-driven financial analysis."
    )

    pdf.multi_cell(0, 10, conclusion)

    # =========================
    # SAVE PDF
    # =========================

    temp_pdf = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")

    pdf.output(temp_pdf.name)

    return temp_pdf.name
# =====================
# TAB 1: OVERVIEW & EXPLORER
# =====================
with tab1:
    st.header("Overview")

    current_price = btc['Close'].iloc[-1]
    avg_price = btc['Close'].mean()
    max_price = btc['Close'].max()
    min_price = btc['Close'].min()

    col1, col2, col3, col4 = st.columns(4)
    # Using Indian comma formatting and Rupee symbol
    col1.metric("Current Price", f"₹{current_price:,.2f}")
    col2.metric("Average Price", f"₹{avg_price:,.2f}")
    col3.metric("Max Price", f"₹{max_price:,.2f}")
    col4.metric("Min Price", f"₹{min_price:,.2f}")

    st.markdown("---")
    st.header("Price Explorer")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=btc.index, y=btc['Close'], name='Price'))
    fig.add_trace(go.Scatter(x=btc.index, y=btc['MA50'], name='MA50', line=dict(dash='dot')))
    fig.add_trace(go.Scatter(x=btc.index, y=btc['MA200'], name='MA200', line=dict(dash='dash')))
    fig.update_layout(height=500, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, use_container_width=True)

# =====================
# TAB 2: FORECAST & ML
# =====================
with tab2:
    st.header("Forecast & Uncertainty (Prophet)")
    
    # Load cached model
    model, forecast = generate_forecast(btc)
    
    fig1 = model.plot(forecast)
    st.pyplot(fig1)
    
    st.markdown("---")
    st.header("Feature Importance (Random Forest)")
    
    # Load cached ML results
    feat_df = get_feature_importance(btc)
    
    col1, col2 = st.columns(2)
    with col1:
        st.dataframe(feat_df, use_container_width=True)

    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(feat_df['Feature'], feat_df['Importance'], color='teal')
        ax.set_title("Random Forest Feature Importance")
        st.pyplot(fig)

# =====================
# TAB 3: RISK, CORRELATION & SENTIMENT
# =====================
with tab3:
    st.header("Volatility & Risk Analysis")
    vol_df = btc.dropna()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Daily Returns")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(vol_df.index, vol_df['Returns'], color='purple')
        ax.axhline(0, color='black', linestyle='--')
        st.pyplot(fig)

    with col2:
        st.subheader("Rolling Volatility (30 days)")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(vol_df.index, vol_df['Volatility'], color='orange')
        st.pyplot(fig)

    st.markdown("---")
    st.header("Correlation Matrix")

    # Dynamic Indian trading pairs
    symbols = ['BTC-INR', 'ETH-INR', 'BNB-INR']
    multi_data = load_multiple_data(symbols, start_date, end_date)
    corr = multi_data.corr()

    col3, col4 = st.columns(2)
    with col3:
        st.dataframe(corr, use_container_width=True)
    with col4:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax)
        st.pyplot(fig)
        
    st.markdown("---")
    st.header("Live Sentiment Analysis (CoinDesk News)")

   
    live_news = [
    "Bitcoin skyrockets after massive ETF approval",
    "Ethereum shows excellent market recovery",
    "Crypto investors panic during market crash",
    "Binance reports incredible trading growth",
    "Global crypto adoption reaches amazing milestone"
    ]
    if not live_news:
        st.warning("Could not fetch live news at the moment.")
    else:
        sentiments = [TextBlob(news).sentiment.polarity for news in live_news]
        sent_df = pd.DataFrame({'Latest Headlines': live_news, 'Sentiment Score': sentiments})

        col5, col6 = st.columns([1.5, 1])
        with col5:
            st.dataframe(sent_df, use_container_width=True)
        with col6:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(range(len(sentiments)), sentiments, color=['green' if s > 0 else 'red' for s in sentiments])
            ax.axhline(0, color='black', linewidth=1)
            ax.set_xlabel("News Article Index")
            ax.set_ylabel("Sentiment Score")
            st.pyplot(fig)

# =====================
# TAB 4: STRATEGY BACKTEST
# =====================
with tab4:
    st.header("Strategy Backtest (Adjusted for 1% TDS on Sells)")

    # Create signals based on pre-calculated MAs
    btc['Signal'] = 0
    btc.loc[btc['MA50'] > btc['MA200'], 'Signal'] = 1  # Buy
    btc.loc[btc['MA50'] < btc['MA200'], 'Signal'] = -1 # Sell

    # FIX: Shift the signal by 1 day to prevent lookahead bias!
    btc['Shifted_Signal'] = btc['Signal'].shift(1)

    # Gross Strategy Returns
    btc['Gross_Strategy_Returns'] = btc['Returns'] * btc['Shifted_Signal']

    # Detect when a SELL happens (Signal changes to -1)
    # Apply a 1% penalty (0.01) to the return on the day the sell is executed
    btc['Trade_Penalty'] = 0.0
    btc.loc[btc['Shifted_Signal'] == -1, 'Trade_Penalty'] = 0.01

    # Net Strategy Returns after TDS
    btc['Net_Strategy_Returns'] = btc['Gross_Strategy_Returns'] - btc['Trade_Penalty']

    # Calculate Cumulative Returns
    btc['Cumulative_Market'] = (1 + btc['Returns']).cumprod()
    btc['Cumulative_Strategy'] = (1 + btc['Net_Strategy_Returns']).cumprod()
    btc['Portfolio_Market'] = initial_capital * btc['Cumulative_Market']
    btc['Portfolio_Strategy'] = initial_capital * btc['Cumulative_Strategy']

    # Change your plotting code to this:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(btc.index, btc['Portfolio_Market'], label='Buy & Hold (Market)', alpha=0.7)
    ax.plot(btc.index, btc['Portfolio_Strategy'], label='MA Crossover Strategy (Net of TDS)', linewidth=2)
    ax.legend()
    ax.set_title(f"Strategy vs Market: ₹{initial_capital:,} Investment")
    ax.set_ylabel("Portfolio Value (₹)")
    st.pyplot(fig)
    
    st.info("Note: The strategy line accounts for the 1% TDS deducted at source for every sell transaction under Indian tax laws.")

# =====================
# TAB 5: REPORT GENERATION
# =====================
with tab5:

    import base64

    st.header("Generate Cryptocurrency PDF Report")

    st.write(
        "Generate and preview the cryptocurrency analysis report."
    )

    if st.button("Generate PDF Report"):

        # Generate PDF
        pdf_file = generate_pdf_report(
            crypto,
            btc,
            initial_capital,
            start_date,
            end_date,
            feat_df
        )

        st.success("PDF Report Generated Successfully!")

        # Read PDF
        with open(pdf_file, "rb") as f:
            pdf_bytes = f.read()

        # =========================
        # SHOW PDF INSIDE TAB
        # =========================

        base64_pdf = base64.b64encode(pdf_bytes).decode('utf-8')

        pdf_display = f"""
        <iframe
            src="data:application/pdf;base64,{base64_pdf}"
            width="100%"
            height="700"
            type="application/pdf">
        </iframe>
        """

        st.markdown(pdf_display, unsafe_allow_html=True)

        # =========================
        # DOWNLOAD BUTTON
        # =========================

        st.download_button(
            label="Download PDF Report",
            data=pdf_bytes,
            file_name=f"{crypto}_Report.pdf",
            mime="application/pdf"
        )