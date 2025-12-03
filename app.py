import streamlit as st
import google.generativeai as genai
from dotenv import load_dotenv
import os
import yfinance as yf
import plotly.graph_objects as go
from datetime import datetime, timedelta
import pandas as pd

# Set page config
st.set_page_config(
    page_title="Gemini AI Assistant",
    page_icon="✨",
    layout="centered"
)

# Initialize session state for chat history
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Sidebar for API key input
with st.sidebar:
    st.title("🔑 Gemini API Settings")
    api_key = st.text_input("Enter your Gemini API Key:", 
                          type="password",
                          value=os.getenv("GEMINI_API_KEY") or "")
    
    if not api_key:
        st.warning("Please enter your Gemini API key to continue")
    else:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.5-pro')
        st.success("API Key configured successfully!")

# Main app
def get_stock_data(ticker, period='1y'):
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period)
        return hist
    except Exception as e:
        st.error(f"Error fetching data for {ticker}: {str(e)}")
        return None

def plot_stock_chart(data, ticker):
    if data is None or data.empty:
        return None
        
    fig = go.Figure()
    
    # Candlestick chart
    fig.add_trace(go.Candlestick(x=data.index,
                    open=data['Open'],
                    high=data['High'],
                    low=data['Low'],
                    close=data['Close'],
                    name='Price'))
    
    # Moving averages
    for window in [20, 50]:
        data[f'SMA{window}'] = data['Close'].rolling(window=window).mean()
        fig.add_trace(go.Scatter(x=data.index, 
                               y=data[f'SMA{window}'],
                               name=f'SMA {window}'))
    
    fig.update_layout(
        title=f'{ticker.upper()} Stock Price',
        yaxis_title='Price',
        xaxis_title='Date',
        template='plotly_dark',
        height=600,
        showlegend=True
    )
    
    # Remove rangeslider for cleaner look
    fig.update_xaxes(rangeslider_visible=False)
    
    return fig

def get_ai_insights(ticker, data, model):
    if data is None or data.empty:
        return "Unable to generate insights: No data available for this ticker."
    
    # Prepare data summary for the AI
    latest = data.iloc[-1]
    prev_close = data.iloc[-2]['Close'] if len(data) > 1 else latest['Close']
    price_change = latest['Close'] - prev_close
    pct_change = (price_change / prev_close) * 100
    
    # Calculate some basic technical indicators
    data['SMA20'] = data['Close'].rolling(window=20).mean()
    data['SMA50'] = data['Close'].rolling(window=50).mean()
    data['RSI'] = calculate_rsi(data['Close'])
    
    # Get the latest values
    latest_rsi = data['RSI'].iloc[-1]
    volume = latest['Volume']
    avg_volume = data['Volume'].mean()
    
    # Create a prompt for the AI
    prompt = f"""
    Provide a concise technical analysis for {ticker.upper()} stock based on the following data:
    - Current Price: ${latest['Close']:.2f}
    - Previous Close: ${prev_close:.2f}
    - Price Change: {price_change:+.2f} ({pct_change:+.2f}%)
    - Volume: {volume:,.0f} (Avg: {avg_volume:,.0f})
    - RSI (14): {latest_rsi:.2f}
    - 20-day SMA: ${data['SMA20'].iloc[-1]:.2f}
    - 50-day SMA: ${data['SMA50'].iloc[-1]:.2f}
    
    Provide 3-4 bullet points of key insights and potential trading signals.
    """
    
    try:
        response = model.generate_content(prompt)
        response_text = ""
        if response.parts:
            for part in response.parts:
                if hasattr(part, 'text'):
                    response_text += part.text
        return response_text or "No response generated"
    except Exception as e:
        return f"Error generating insights: {str(e)}"

def calculate_rsi(prices, period=14):
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def main():
    st.title("📈 Stock Market Dashboard with AI Insights")
    st.caption("Analyze stocks and get AI-powered insights using Gemini")
    
    # Stock Dashboard Section
    st.header("Stock Analysis")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        # Stock input
        ticker = st.text_input("Enter Stock Ticker (e.g., AAPL, MSFT, GOOGL):", "AAPL")
        period = st.selectbox("Time Period:", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3)
        
        # Fetch and display stock data
        if ticker:
            stock_data = get_stock_data(ticker, period)
            
            if stock_data is not None and not stock_data.empty:
                latest = stock_data.iloc[-1]
                prev_close = stock_data.iloc[-2]['Close'] if len(stock_data) > 1 else latest['Close']
                price_change = latest['Close'] - prev_close
                pct_change = (price_change / prev_close) * 100
                
                st.metric(
                    label=f"{ticker.upper()} Price",
                    value=f"${latest['Close']:.2f}",
                    delta=f"{price_change:+.2f} ({pct_change:+.2f}%)"
                )
                
                # Display additional metrics
                st.subheader("Key Metrics")
                col1_1, col1_2 = st.columns(2)
                with col1_1:
                    st.metric("Open", f"${latest['Open']:.2f}")
                    st.metric("High", f"${latest['High']:.2f}")
                with col1_2:
                    st.metric("Low", f"${latest['Low']:.2f}")
                    st.metric("Volume", f"{latest['Volume']:,.0f}")
                
                # Generate AI Insights
                if st.button("Generate AI Insights"):
                    with st.spinner("Analyzing stock data..."):
                        insights = get_ai_insights(ticker, stock_data, model)
                        st.session_state.chat_history.append({"role": "assistant", "content": f"**AI Analysis for {ticker.upper()}**\n\n{insights}"})
    
    with col2:
        # Display the stock chart
        if 'stock_data' in locals() and stock_data is not None and not stock_data.empty:
            fig = plot_stock_chart(stock_data, ticker)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
    
    # Chat interface section
    st.header("💬 Chat with AI Assistant")
    
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask me about the stock market or anything else..."):
        if not api_key:
            st.error("Please enter your API key in the sidebar first!")
            return
            
            # Add user message to chat history
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Check if the prompt is about stock analysis
                    if any(word in prompt.lower() for word in ['stock', 'price', 'analyze', 'analysis', 'chart', 'trend', ticker.lower()]):
                        # If we have stock data, include it in the context
                        if 'stock_data' in locals() and stock_data is not None and not stock_data.empty:
                            context = f"Current stock being analyzed: {ticker.upper()}. "
                            context += f"Current price: ${stock_data['Close'].iloc[-1]:.2f}. "
                            context += f"Previous close: ${stock_data['Close'].iloc[-2] if len(stock_data) > 1 else stock_data['Close'].iloc[-1]:.2f}."
                            enhanced_prompt = f"{context} {prompt}"
                            response = model.generate_content(enhanced_prompt)
                        else:
                            response = model.generate_content(prompt)
                    else:
                        response = model.generate_content(prompt)
                    
                    # Process the response
                    response_text = ""
                    if hasattr(response, 'parts'):
                        for part in response.parts:
                            if hasattr(part, 'text'):
                                response_text += part.text
                    elif hasattr(response, 'text'):
                        response_text = response.text
                    else:
                        response_text = "No response generated"
                    st.markdown(response_text)
                    st.session_state.chat_history.append({"role": "assistant", "content": response_text})
                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.chat_history.append({"role": "assistant", "content": error_msg})

if __name__ == "__main__":
    main()
