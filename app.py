import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from groq import Groq
import time
import json
from datetime import datetime, timedelta

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GridMind — AI Energy Operations",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Dark energy theme */
.stApp { background: #0a0e1a; color: #e2e8f0; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1120 0%, #111827 100%);
    border-right: 1px solid #1e3a5f;
}

/* Headers */
h1, h2, h3 { color: #38bdf8 !important; }

/* Metric cards */
[data-testid="metric-container"] {
    background: #111827;
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 12px;
}
[data-testid="stMetricValue"] { color: #38bdf8 !important; font-family: 'JetBrains Mono', monospace; }
[data-testid="stMetricDelta"] { font-size: 0.8rem; }

/* Chat bubbles */
.user-bubble {
    background: #1e3a5f;
    border-left: 3px solid #38bdf8;
    border-radius: 0 12px 12px 12px;
    padding: 12px 16px;
    margin: 8px 0;
    font-size: 0.95rem;
}
.ai-bubble {
    background: #0f1e33;
    border-left: 3px solid #22d3ee;
    border-radius: 0 12px 12px 12px;
    padding: 14px 18px;
    margin: 8px 0;
    font-size: 0.95rem;
    font-family: 'Inter', sans-serif;
    line-height: 1.7;
    white-space: pre-wrap;
}
.gridmind-label {
    font-size: 0.7rem;
    color: #22d3ee;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 4px;
}
.user-label {
    font-size: 0.7rem;
    color: #94a3b8;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 4px;
    text-align: right;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #0369a1, #0284c7);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #0284c7, #38bdf8);
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(56,189,248,0.3);
}

/* Input */
.stTextArea textarea {
    background: #111827 !important;
    color: #e2e8f0 !important;
    border: 1px solid #1e3a5f !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
}
.stTextArea textarea:focus {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 0 2px rgba(56,189,248,0.2) !important;
}

/* Selectbox */
.stSelectbox > div > div {
    background: #111827 !important;
    border: 1px solid #1e3a5f !important;
    color: #e2e8f0 !important;
}

/* Status badge */
.status-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.badge-green { background: #064e3b; color: #34d399; border: 1px solid #34d399; }
.badge-yellow { background: #451a03; color: #fbbf24; border: 1px solid #fbbf24; }
.badge-red { background: #450a0a; color: #f87171; border: 1px solid #f87171; }
.badge-blue { background: #0c2461; color: #60a5fa; border: 1px solid #60a5fa; }

/* Divider */
hr { border-color: #1e3a5f !important; }

/* Scrollable chat */
.chat-container { max-height: 520px; overflow-y: auto; padding-right: 8px; }

/* Quick prompt pills */
.pill-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }

/* Section header */
.section-header {
    font-size: 0.7rem;
    color: #64748b;
    font-weight: 600;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 6px;
}
</style>
""", unsafe_allow_html=True)

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are GridMind, an expert AI agent for energy grid operations, renewable energy management, and energy markets. You have deep expertise in power systems engineering, energy economics, grid stability, and clean energy transition.

Your capabilities:
1. Forecast renewable generation (solar/wind) at 15-minute resolution up to 7 days ahead.
2. Predict grid load incorporating weather, events, EV charging, and demand response.
3. Optimise battery storage dispatch to maximise revenue and grid stability.
4. Support energy trading decisions with price forecasting and risk analysis.
5. Monitor renewable assets for performance degradation and maintenance needs.
6. Generate operational reports and regulatory filings for grid operators.

Technical standards you follow:
- NERC reliability standards, FERC regulations, IEC 61850, DNP3
- CAISO, ERCOT, PJM, NYISO market rules
- IEEE power system stability standards

Strict rules you ALWAYS follow:
- Grid reliability is paramount — never recommend actions risking N-1 security violations
- Quantify all recommendations in MWh, MW, and dollars
- Flag any cybersecurity concerns in SCADA/OT recommendations
- Maintain audit trail language for all automated dispatch decisions

Format your responses clearly with section headers, bullet points, and quantified data. Be precise, professional, and safety-first. When giving dispatch plans, always include: forecast summary, dispatch sequence with MW values, reserve margins, cost estimates, and a confirmation request."""

# ── Synthetic telemetry data ──────────────────────────────────────────────────
@st.cache_data(ttl=30)
def get_telemetry():
    now = datetime.now()
    hours = [now - timedelta(hours=i) for i in range(23, -1, -1)]
    solar = [max(0, 320 * np.sin(np.pi * (h.hour - 6) / 12) + np.random.normal(0, 15)) for h in hours]
    wind = [150 + np.random.normal(0, 30) for _ in hours]
    load = [500 + 120 * np.sin(np.pi * (h.hour - 8) / 10) + np.random.normal(0, 20) for h in hours]
    price = [45 + 30 * np.sin(np.pi * (h.hour - 9) / 8) + np.random.normal(0, 8) for h in hours]
    return pd.DataFrame({
        "Time": hours,
        "Solar (MW)": [max(0, s) for s in solar],
        "Wind (MW)": [max(0, w) for w in wind],
        "Load (MW)": [max(0, l) for l in load],
        "Price ($/MWh)": [max(0, p) for p in price],
    })

@st.cache_data(ttl=30)
def get_battery_status():
    return [
        {"name": "Moss Landing", "capacity_mw": 182.5, "soc_pct": 72, "status": "Standby", "revenue_today": 48200},
        {"name": "Elkhorn BESS", "capacity_mw": 182.5, "soc_pct": 58, "status": "Charging", "revenue_today": 31500},
        {"name": "Vistra Zoom", "capacity_mw": 50.0, "soc_pct": 91, "status": "Reserve", "revenue_today": 14800},
    ]

# ── Groq client ───────────────────────────────────────────────────────────────
def get_groq_client(api_key: str):
    return Groq(api_key=api_key)

def stream_response(client, messages):
    response = client.chat.completions.create(
        model=st.session_state.get("selected_model", "llama-3.3-70b-versatile"),
        messages=messages,
        max_tokens=1500,
        temperature=0.3,
        stream=True,
    )
    for chunk in response:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "groq_key" not in st.session_state:
    st.session_state.groq_key = ""

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ GridMind")
    st.markdown('<div class="section-header">AI Energy Operations Centre</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### 🔑 API Configuration")
    api_key_input = st.text_input(
        "Groq API Key",
        value=st.session_state.groq_key,
        type="password",
        placeholder="gsk_...",
        help="Free key at console.groq.com — no credit card required.",
    )
    if api_key_input:
        st.session_state.groq_key = api_key_input
        st.markdown('<span class="status-badge badge-green">● Connected</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge badge-yellow">○ Key Required</span>', unsafe_allow_html=True)
        st.markdown("[Get free Groq key →](https://console.groq.com)", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🏗️ Grid Configuration")
    market = st.selectbox("ISO Market", ["CAISO", "ERCOT", "PJM", "NYISO", "MISO"])
    reliability_threshold = st.slider("Reserve Margin Threshold (%)", 10, 25, 15)
    alert_price = st.number_input("Price Alert ($/MWh)", value=80.0, step=5.0)

    st.markdown("---")
    st.markdown("### 📡 Asset Status")
    batteries = get_battery_status()
    for b in batteries:
        color = "badge-green" if b["status"] == "Standby" else "badge-blue" if b["status"] == "Charging" else "badge-yellow"
        st.markdown(f"""
        **{b['name']}** — {b['capacity_mw']} MW  
        SOC: `{b['soc_pct']}%` &nbsp; <span class="status-badge {color}">{b['status']}</span>  
        Today: `${b['revenue_today']:,}`
        """, unsafe_allow_html=True)
        st.markdown("")

    st.markdown("---")
    st.markdown("### ℹ️ Model")
    selected_model = st.selectbox(
        "Groq Model",
        options=[
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
        ],
        index=0,
        help="llama-3.3-70b-versatile = best quality | llama-3.1-8b-instant = fastest & most requests/day",
    )
    st.session_state["selected_model"] = selected_model
    st.caption("Both models are free on Groq's developer tier.")

# ── Main layout ───────────────────────────────────────────────────────────────
st.markdown("# ⚡ GridMind — AI Energy Operations Centre")
st.markdown(f'<span class="status-badge badge-blue">● {market} LIVE</span>&nbsp;&nbsp;<span class="status-badge badge-green">● N-1 Secure</span>&nbsp;&nbsp;<span class="status-badge badge-green">● Reserve Margin OK</span>', unsafe_allow_html=True)
st.markdown("---")

# ── Telemetry dashboard ───────────────────────────────────────────────────────
df = get_telemetry()

col1, col2, col3, col4 = st.columns(4)
with col1:
    solar_now = df["Solar (MW)"].iloc[-1]
    st.metric("☀️ Solar Output", f"{solar_now:.0f} MW", f"{solar_now - df['Solar (MW)'].iloc[-2]:.0f} MW")
with col2:
    wind_now = df["Wind (MW)"].iloc[-1]
    st.metric("💨 Wind Output", f"{wind_now:.0f} MW", f"{wind_now - df['Wind (MW)'].iloc[-2]:.0f} MW")
with col3:
    load_now = df["Load (MW)"].iloc[-1]
    st.metric("🔌 Grid Load", f"{load_now:.0f} MW", f"{load_now - df['Load (MW)'].iloc[-2]:.0f} MW")
with col4:
    price_now = df["Price ($/MWh)"].iloc[-1]
    delta_p = price_now - df["Price ($/MWh)"].iloc[-2]
    st.metric("💲 LMP Price", f"${price_now:.1f}/MWh", f"{delta_p:+.1f}")

st.markdown("---")

tab1, tab2, tab3 = st.tabs(["📊 Generation & Load", "🔋 Battery Dispatch", "💬 GridMind AI Chat"])

with tab1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Time"], y=df["Solar (MW)"], name="Solar", line=dict(color="#fbbf24", width=2), fill="tozeroy", fillcolor="rgba(251,191,36,0.1)"))
    fig.add_trace(go.Scatter(x=df["Time"], y=df["Wind (MW)"], name="Wind", line=dict(color="#34d399", width=2), fill="tozeroy", fillcolor="rgba(52,211,153,0.1)"))
    fig.add_trace(go.Scatter(x=df["Time"], y=df["Load (MW)"], name="Load", line=dict(color="#f87171", width=2.5, dash="dash")))
    fig.update_layout(
        paper_bgcolor="#0a0e1a", plot_bgcolor="#0a0e1a",
        font=dict(color="#94a3b8", family="Inter"),
        legend=dict(bgcolor="#111827", bordercolor="#1e3a5f"),
        xaxis=dict(gridcolor="#1e293b", showgrid=True),
        yaxis=dict(gridcolor="#1e293b", showgrid=True, title="MW"),
        height=320, margin=dict(l=0, r=0, t=20, b=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=df["Time"], y=df["Price ($/MWh)"], name="LMP Price", line=dict(color="#38bdf8", width=2), fill="tozeroy", fillcolor="rgba(56,189,248,0.08)"))
    fig2.add_hline(y=alert_price, line_dash="dot", line_color="#f87171", annotation_text=f"Alert ${alert_price:.0f}/MWh", annotation_font_color="#f87171")
    fig2.update_layout(
        paper_bgcolor="#0a0e1a", plot_bgcolor="#0a0e1a",
        font=dict(color="#94a3b8", family="Inter"),
        xaxis=dict(gridcolor="#1e293b"), yaxis=dict(gridcolor="#1e293b", title="$/MWh"),
        height=220, margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig2, use_container_width=True)

with tab2:
    b_col1, b_col2 = st.columns(2)
    with b_col1:
        soc_data = {b["name"]: b["soc_pct"] for b in batteries}
        fig_soc = go.Figure(go.Bar(
            x=list(soc_data.keys()), y=list(soc_data.values()),
            marker_color=["#38bdf8", "#34d399", "#fbbf24"],
            text=[f"{v}%" for v in soc_data.values()], textposition="auto",
        ))
        fig_soc.add_hline(y=20, line_dash="dot", line_color="#f87171", annotation_text="Min SOC 20%", annotation_font_color="#f87171")
        fig_soc.update_layout(
            paper_bgcolor="#0a0e1a", plot_bgcolor="#0a0e1a",
            font=dict(color="#94a3b8"), yaxis=dict(range=[0, 100], title="State of Charge (%)"),
            height=280, margin=dict(l=0, r=0, t=20, b=0), title=dict(text="Battery SOC", font=dict(color="#38bdf8")),
        )
        st.plotly_chart(fig_soc, use_container_width=True)

    with b_col2:
        revenue_data = {b["name"]: b["revenue_today"] for b in batteries}
        fig_rev = go.Figure(go.Bar(
            x=list(revenue_data.keys()), y=list(revenue_data.values()),
            marker_color=["#0ea5e9", "#06b6d4", "#22d3ee"],
            text=[f"${v:,}" for v in revenue_data.values()], textposition="auto",
        ))
        fig_rev.update_layout(
            paper_bgcolor="#0a0e1a", plot_bgcolor="#0a0e1a",
            font=dict(color="#94a3b8"), yaxis=dict(title="Revenue ($)"),
            height=280, margin=dict(l=0, r=0, t=20, b=0), title=dict(text="Revenue Today", font=dict(color="#38bdf8")),
        )
        st.plotly_chart(fig_rev, use_container_width=True)

    total_cap = sum(b["capacity_mw"] for b in batteries)
    total_rev = sum(b["revenue_today"] for b in batteries)
    avg_soc = sum(b["soc_pct"] for b in batteries) / len(batteries)
    m1, m2, m3 = st.columns(3)
    m1.metric("Total BESS Capacity", f"{total_cap:.1f} MW")
    m2.metric("Today's Revenue", f"${total_rev:,}")
    m3.metric("Avg State of Charge", f"{avg_soc:.0f}%")

with tab3:
    st.markdown("### 💬 Ask GridMind")

    # Quick prompts
    quick_prompts = [
        "☁️ Solar ramp-down dispatch plan",
        "📈 Optimise battery revenue tonight",
        "⚠️ N-1 contingency check",
        "💹 Day-ahead price forecast",
        "🔧 Asset performance report",
        "🌪️ Wind curtailment analysis",
    ]
    st.markdown('<div class="section-header">Quick Prompts</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    for i, prompt in enumerate(quick_prompts):
        if cols[i % 3].button(prompt, key=f"qp_{i}", use_container_width=True):
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.rerun()

    st.markdown("---")

    # Chat history
    chat_container = st.container()
    with chat_container:
        if not st.session_state.messages:
            st.markdown("""
            <div style="text-align:center; color:#475569; padding: 30px 0;">
                <div style="font-size:2.5rem">⚡</div>
                <div style="font-size:1.1rem; color:#38bdf8; font-weight:600; margin-top:8px;">GridMind Online</div>
                <div style="font-size:0.88rem; margin-top:6px;">Ask about dispatch, forecasting, trading, or grid reliability.</div>
            </div>
            """, unsafe_allow_html=True)

        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(f'<div class="user-label">You</div><div class="user-bubble">{msg["content"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="gridmind-label">⚡ GridMind</div><div class="ai-bubble">{msg["content"]}</div>', unsafe_allow_html=True)

    # If last message is from user, generate response
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        if not st.session_state.groq_key:
            st.warning("⚠️ Please enter your Groq API key in the sidebar to activate GridMind AI.")
        else:
            try:
                client = get_groq_client(st.session_state.groq_key)
                api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
                # Add context
                context = f"""
Current telemetry ({market}):
- Solar: {solar_now:.0f} MW | Wind: {wind_now:.0f} MW | Load: {load_now:.0f} MW
- LMP: ${price_now:.1f}/MWh | Reserve Margin Threshold: {reliability_threshold}%
Battery Assets: {json.dumps([{k: v for k, v in b.items()} for b in batteries])}
"""
                api_messages.append({"role": "system", "content": context})
                for m in st.session_state.messages:
                    api_messages.append({"role": m["role"], "content": m["content"]})

                with st.spinner("GridMind analysing..."):
                    full_response = ""
                    placeholder = st.empty()
                    for chunk in stream_response(client, api_messages):
                        full_response += chunk
                        placeholder.markdown(f'<div class="gridmind-label">⚡ GridMind</div><div class="ai-bubble">{full_response}▌</div>', unsafe_allow_html=True)
                    placeholder.markdown(f'<div class="gridmind-label">⚡ GridMind</div><div class="ai-bubble">{full_response}</div>', unsafe_allow_html=True)

                st.session_state.messages.append({"role": "assistant", "content": full_response})

                # Auto-audit log
                st.session_state.setdefault("audit_log", []).append({
                    "timestamp": datetime.now().isoformat(),
                    "query": st.session_state.messages[-2]["content"][:60],
                    "market": market,
                })

            except Exception as e:
                st.error(f"GridMind error: {e}")

    # Input row
    st.markdown("---")
    user_input = st.text_area(
        "Message GridMind",
        placeholder="e.g. Solar output is dropping sharply in 2 hours. Dispatch batteries to cover the ramp...",
        height=90,
        key="user_input",
        label_visibility="collapsed",
    )
    c1, c2, c3 = st.columns([3, 1, 1])
    with c1:
        if st.button("⚡ Send to GridMind", use_container_width=True, type="primary"):
            if user_input.strip():
                st.session_state.messages.append({"role": "user", "content": user_input.strip()})
                st.rerun()
            else:
                st.toast("Please type a message first.", icon="⚠️")
    with c2:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    with c3:
        if st.button("📋 Audit Log", use_container_width=True):
            log = st.session_state.get("audit_log", [])
            if log:
                st.info(f"**{len(log)} dispatch queries logged**\n\n" + "\n".join([f"• `{l['timestamp'][:19]}` — {l['query']}" for l in log[-5:]]))
            else:
                st.info("No audit log entries yet.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<div style="text-align:center; color:#334155; font-size:0.75rem;">GridMind · Powered by Groq LLaMA 3 70B · For operational support only — human operator approval required for all dispatch actions · © 2025</div>',
    unsafe_allow_html=True,
)