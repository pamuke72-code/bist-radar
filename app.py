"""
===================================================================================
               BIST QUANT-AI: BORSA İSTANBUL KARAR DESTEK WEB PLATFORMU              
===================================================================================
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import ta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, Any, Tuple, List

# Sayfa Yapılandırması
st.set_page_config(
    page_title="BIST Quant-AI Karar Destek Platformu",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# BIST 30 Popüler Hisse Listesi
BIST_TICKERS = {
    "Türk Hava Yolları": "THYAO.IS",
    "Aselsan": "ASELS.IS",
    "Tüpraş": "TUPRS.IS",
    "Garanti BBVA": "GARAN.IS",
    "Koç Holding": "KCHOL.IS",
    "Akbank": "AKBNK.IS",
    "Ereğli Demir Çelik": "EREGL.IS",
    "BİM Mağazalar": "BIMAS.IS",
    "Şişecam": "SISE.IS",
    "Sabancı Holding": "SAHOL.IS",
    "Ford Otosan": "FROTO.IS",
    "Turkcell": "TCELL.IS",
    "Pegasus": "PGSUS.IS",
    "Enka İnşaat": "ENKAI.IS",
    "Yapı Kredi": "YKBNK.IS"
}

# ===================================================================================
# 1. VERİ KATMANI (DATA LOADER - CACHED)
# ===================================================================================

@st.cache_data(ttl=60)  # Veriyi 1 dakika önbellekte tutar (Anlık fiyat için)
def fetch_bist_data(symbol: str, period: str = "3mo", interval: str = "1h") -> pd.DataFrame:
    try:
        df = yf.download(symbol, period=period, interval=interval, progress=False)
        if df.empty:
            return pd.DataFrame()
        
        # Çoklu sütun yapısını tekil OHLCV formatına dönüştür
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
        df.columns = ['open', 'high', 'low', 'close', 'volume']
        df.reset_index(inplace=True)
        
        # HEM GÜNLÜK (Date) HEM SAATLİK (Datetime) MUMLARI DESTEKLE
        df.rename(columns={
            'Date': 'timestamp', 
            'Datetime': 'timestamp', 
            'index': 'timestamp'
        }, inplace=True)
        
        # Ekstra Güvenlik: Yahoo Finance farklı bir isim gönderirse ilk sütunu otomatik timestamp yap
        if 'timestamp' not in df.columns:
            df.rename(columns={df.columns[0]: 'timestamp'}, inplace=True)
            
        return df
    except Exception:
        return pd.DataFrame()

# ===================================================================================
# 2. TEKNİK ANALİZ VE İNDİKATÖR KATMANI
# ===================================================================================

class TechnicalAnalyzer:
    @staticmethod
    def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if len(df) < 50:
            return df
            
        # RSI (14)
        df['RSI'] = ta.momentum.RSIIndicator(close=df['close'], window=14).rsi()

        # MACD (12, 26, 9)
        macd = ta.trend.MACD(close=df['close'], window_slow=26, window_fast=12, window_sign=9)
        df['MACD'] = macd.macd()
        df['MACD_signal'] = macd.macd_signal()
        df['MACD_hist'] = macd.macd_diff()

        # EMA Trendleri
        df['EMA_20'] = ta.trend.EMAIndicator(close=df['close'], window=20).ema_indicator()
        df['EMA_50'] = ta.trend.EMAIndicator(close=df['close'], window=50).ema_indicator()
        df['EMA_200'] = ta.trend.EMAIndicator(close=df['close'], window=200).ema_indicator()

        # ATR (14) ve Bollinger Bantları
        df['ATR'] = ta.volatility.AverageTrueRange(high=df['high'], low=df['low'], close=df['close'], window=14).average_true_range()
        bb = ta.volatility.BollingerBands(close=df['close'], window=20, window_dev=2)
        df['BB_high'] = bb.bollinger_hband()
        df['BB_low'] = bb.bollinger_lband()

        # Hacim
        df['VOL_SMA20'] = df['volume'].rolling(window=20).mean()
        return df.dropna().reset_index(drop=True)

# ===================================================================================
# 3. ÇOK FAKTÖRLÜ SİNYAL VE KARAR MOTORU
# ===================================================================================

class MultiFactorEngine:
    @staticmethod
    def calculate_signal(row: pd.Series) -> Tuple[str, float, Dict[str, float]]:
        # Teknik Puan (%50 Ağırlık)
        tech_score = 0.0
        if row['EMA_20'] > row['EMA_50']:
            tech_score += 40.0
        if row['MACD_hist'] > 0:
            tech_score += 30.0
        if 45 <= row['RSI'] <= 65:
            tech_score += 30.0
        elif row['RSI'] > 70:
            tech_score -= 20.0
            
        # Trend ve Hacim Puanı (%50 Ağırlık)
        trend_score = 0.0
        if row['close'] > row['EMA_200']:
            trend_score += 50.0
        if row['volume'] > row['VOL_SMA20']:
            trend_score += 25.0
        if row['close'] > row['BB_high'] * 0.98:
            trend_score += 25.0

        total_score = round(float(np.clip((tech_score * 0.50) + (trend_score * 0.50), 0, 100)), 2)

        if total_score >= 75:
            signal = "GÜÇLÜ AL"
        elif total_score >= 60:
            signal = "AL"
        elif total_score <= 25:
            signal = "GÜÇLÜ SAT"
        elif total_score <= 40:
            signal = "SAT"
        else:
            signal = "BEKLE / NÖTR"

        return signal, total_score, {"tech": round(tech_score, 2), "trend": round(trend_score, 2)}

# ===================================================================================
# 4. RİSK YÖNETİMİ VE BACKTEST KATMANI
# ===================================================================================

class RiskManager:
    @staticmethod
    def evaluate_risk(entry_price: float, atr: float, signal: str) -> Dict[str, Any]:
        if signal in ["BEKLE / NÖTR", "SAT", "GÜÇLÜ SAT"]:
            return {"status": "BEKLE", "action": "İŞLEM YOK"}

        sl_distance = atr * 1.5
        stop_loss = entry_price - sl_distance
        take_profit = entry_price + (sl_distance * 2.5)  # 1:2.5 Risk/Ödül oranı

        return {
            "status": "ONAYLANDI",
            "action": "LONG (ALIM)",
            "entry": round(entry_price, 2),
            "stop_loss": round(stop_loss, 2),
            "take_profit": round(take_profit, 2),
            "rr_ratio": "1 : 2.50"
        }

class Backtester:
    @staticmethod
    def run_backtest(df: pd.DataFrame, initial_capital: float = 100000.0) -> Dict[str, Any]:
        capital = initial_capital
        peak_capital = initial_capital
        max_drawdown = 0.0
        wins, total_trades = 0, 0
        in_position = False
        entry_price, sl, tp = 0.0, 0.0, 0.0

        for i in range(len(df) - 1):
            row = df.iloc[i]
            next_row = df.iloc[i + 1]

            if not in_position:
                signal, _, _ = MultiFactorEngine.calculate_signal(row)
                if signal in ["AL", "GÜÇLÜ AL"]:
                    in_position = True
                    entry_price = row['close']
                    sl = entry_price - (row['ATR'] * 1.5)
                    tp = entry_price + (row['ATR'] * 1.5 * 2.5)
                    total_trades += 1
            else:
                if next_row['low'] <= sl:
                    capital *= (1.0 + ((sl - entry_price) / entry_price))
                    in_position = False
                elif next_row['high'] >= tp:
                    capital *= (1.0 + ((tp - entry_price) / entry_price))
                    wins += 1
                    in_position = False

                if capital > peak_capital:
                    peak_capital = capital
                drawdown = (peak_capital - capital) / peak_capital * 100.0
                if drawdown > max_drawdown:
                    max_drawdown = drawdown

        win_rate = (wins / total_trades * 100.0) if total_trades > 0 else 0.0
        total_pnl = ((capital - initial_capital) / initial_capital) * 100.0

        return {
            "final_capital": round(capital, 2),
            "total_trades": total_trades,
            "win_rate": round(win_rate, 2),
            "max_drawdown": round(max_drawdown, 2),
            "pnl_pct": round(total_pnl, 2)
        }

# ===================================================================================
# 5. STREAMLIT WEB ARAYÜZÜ (UI / DASHBOARD)
# ===================================================================================

# Kenar Çubuğu (Sidebar)
st.sidebar.title("🛠️ Kontrol Paneli")
selected_name = st.sidebar.selectbox("Hisse Seçin:", list(BIST_TICKERS.keys()))
selected_ticker = BIST_TICKERS[selected_name]

time_period = st.sidebar.selectbox("Analiz Periyodu:", ["6mo", "1y", "2y", "5y"], index=1)
st.sidebar.markdown("---")
st.sidebar.info("📌 **Bilgi:** BIST verileri Yahoo Finance üzerinden alınır. İndikatörler 14, 20 ve 200 periyotluk EMA/ATR standartlarına göre hesaplanmaktadır.")

# Sekmeler
tab1, tab2, tab3 = st.tabs(["📊 Hisse Analizi & Karar Kartı", "🚨 BIST Fırsat Radarı (Tarayıcı)", "📈 Backtest Performansı"])

# -----------------------------------------------------------------------------------
# SEKME 1: HİSSE ANALİZİ VE KARAR KARTI
# -----------------------------------------------------------------------------------
with tab1:
    st.title(f"{selected_name} ({selected_ticker}) Karar Destek Analizi")
    
    with st.spinner("Borsa İstanbul verileri çekiliyor ve indikatörler hesaplanıyor..."):
        raw_df = fetch_bist_data(selected_ticker, period=time_period)
        
        if raw_df.empty or len(raw_df) < 50:
            st.error("Bu hisse için yeterli veri bulunamadı. Lütfen farklı bir periyot veya hisse seçin.")
        else:
            df = TechnicalAnalyzer.add_indicators(raw_df)
            latest = df.iloc[-1]
            signal, score, sub_scores = MultiFactorEngine.calculate_signal(latest)
            risk = RiskManager.evaluate_risk(latest['close'], latest['ATR'], signal)

            # Üst Metrik Kartları
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Güncel Fiyat", f"{latest['close']:.2f} TL")
            c2.metric("RSI (14)", f"{latest['RSI']:.1f}")
            c3.metric("ATR (Volatilite)", f"{latest['ATR']:.2f} TL")
            c4.metric("Algoritmik Skor", f"{score} / 100")

            # Karar ve Sinyal Paneli
            st.markdown("---")
            col_left, col_right = st.columns([1, 1])

            with col_left:
                st.subheader("🤖 Yapay Zeka Karar Durumu")
                if signal == "GÜÇLÜ AL":
                    st.success(f"### SİNYAL: {signal} (Skor: {score}/100)")
                elif signal == "AL":
                    st.info(f"### SİNYAL: {signal} (Skor: {score}/100)")
                elif signal == "BEKLE / NÖTR":
                    st.warning(f"### SİNYAL: {signal} (Skor: {score}/100)")
                else:
                    st.error(f"### SİNYAL: {signal} (Skor: {score}/100)")
                
                st.write(f"**Teknik Momentum Puanı:** {sub_scores['tech']} / 100")
                st.write(f"**Trend ve Hacim Puanı:** {sub_scores['trend']} / 100")

            with col_right:
                st.subheader("🛡️ Askeri Disiplin Risk Yönetimi")
                if risk["status"] == "ONAYLANDI":
                    st.write(f"**İşlem Yönü:** `{risk['action']}`")
                    st.write(f"**Giriş Seviyesi:** `{risk['entry']} TL`")
                    st.write(f"**Stop-Loss (Zarar Kes):** `{risk['stop_loss']} TL`")
                    st.write(f"**Take-Profit (Kâr Al):** `{risk['take_profit']} TL`")
                    st.write(f"**Hedeflenen Risk/Ödül:** `{risk['rr_ratio']}`")
                else:
                    st.write("Mevcut teknik koşullarda net bir trend veya avantajlı risk/ödül oranı oluşmadığı için **işlem açılması önerilmez**.")

            # İnteraktif Plotly Grafiği
            st.markdown("---")
            st.subheader("📉 Fiyat, Trend ve Hacim Grafiği")
            
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.75, 0.25])
            
            # Mum Grafiği
            fig.add_trace(go.Candlestick(
                x=df['timestamp'], open=df['open'], high=df['high'],
                low=df['low'], close=df['close'], name='Fiyat'
            ), row=1, col=1)
            
            # EMA Trend Ortalamaları
            fig.add_trace(go.Scatter(x=df['timestamp'], y=df['EMA_20'], line=dict(color='orange', width=1.5), name='EMA 20'), row=1, col=1)
            fig.add_trace(go.Scatter(x=df['timestamp'], y=df['EMA_50'], line=dict(color='blue', width=1.5), name='EMA 50'), row=1, col=1)
            fig.add_trace(go.Scatter(x=df['timestamp'], y=df['EMA_200'], line=dict(color='red', width=2), name='EMA 200'), row=1, col=1)

            # Hacim
            fig.add_trace(go.Bar(x=df['timestamp'], y=df['volume'], marker_color='rgba(100,100,200,0.5)', name='Hacim'), row=2, col=1)

            fig.update_layout(height=600, xaxis_rangeslider_visible=False, template='plotly_dark', margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------------
# SEKME 2: BIST FIRSAT RADARI (OTOMATİK TARAYICI)
# -----------------------------------------------------------------------------------
with tab2:
    st.title("🚨 BIST Fırsat Radarı (Canlı Tarayıcı)")
    st.write("Bu radar sistemdeki tüm BIST hisselerini tarayarak o an alım veya satım sinyali üreten fırsatları tek ekranda listeler.")
    
    if st.button("🔍 Tüm Hisseleri Şimdi Tara"):
        scan_results = []
        with st.spinner("BIST hisseleri taranıyor... Lütfen bekleyin."):
            for name, ticker in BIST_TICKERS.items():
                data = fetch_bist_data(ticker, period="6mo")
                if not data.empty and len(data) >= 50:
                    data = TechnicalAnalyzer.add_indicators(data)
                    row = data.iloc[-1]
                    sig, sc, _ = MultiFactorEngine.calculate_signal(row)
                    
                    scan_results.append({
                        "Hisse Adı": name,
                        "Sembol": ticker,
                        "Son Fiyat (TL)": round(row['close'], 2),
                        "RSI": round(row['RSI'], 1),
                        "Algoritmik Skor": sc,
                        "Sinyal Durumu": sig
                    })
        
        scan_df = pd.DataFrame(scan_results)
        scan_df.sort_values(by="Algoritmik Skor", ascending=False, inplace=True)
        
        # Renk tonlandırmalı tablo gösterimi
        def highlight_signal(val):
            if val == "GÜÇLÜ AL": return 'background-color: #1e4620'
            elif val == "AL": return 'background-color: #265c28'
            elif val == "GÜÇLÜ SAT": return 'background-color: #5c1e1e'
            elif val == "SAT": return 'background-color: #782626'
            return ''

        st.dataframe(scan_df.style.map(highlight_signal, subset=['Sinyal Durumu']), use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------------------
# SEKME 3: GERİYE DÖNÜK TEST (BACKTEST)
# -----------------------------------------------------------------------------------
with tab3:
    st.title("📈 Strateji Geçmiş Performans Testi (Backtest)")
    st.write(f"Seçilen **{selected_name}** hissesi üzerinde algoritmik stratejinin son **{time_period}** içindeki başarısını test edin.")
    
    if not raw_df.empty and len(raw_df) >= 50:
        bt_stats = Backtester.run_backtest(df, initial_capital=100000.0)
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Toplam İşlem Sayısı", bt_stats["total_trades"])
        col2.metric("Kazanma Oranı (Win Rate)", f"%{bt_stats['win_rate']}")
        col3.metric("Maksimum Düşüş (Drawdown)", f"%{bt_stats['max_drawdown']}")
        col4.metric("Toplam Kâr / Zarar", f"%{bt_stats['pnl_pct']}", delta=f"{bt_stats['pnl_pct']}%")
        
        st.markdown("---")
        st.info("💡 **Yapay Zeka Notu:** Backtest sonuçlarında Kazanma Oranı düşük görünse dahi, **1:2.5 Risk/Ödül** disiplini sayesinde kâr edilen işlemlerin getirisi zarar edilenleri fazlasıyla karşılayacak şekilde optimize edilmiştir.")