"""
app.py — Main Streamlit Dashboard
West Bengal Credit Intelligence & Allocation Simulator
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import core
import pdf_export

# ─── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="WB Credit Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a refined, data-dense aesthetic
st.markdown("""
    <style>
    .main { background-color: #0d1117; color: #e6edf3; }
    h1, h2, h3 { color: #58a6ff; font-family: 'Helvetica Neue', sans-serif; }
    .stMetric label { color: #8b949e !important; }
    .stMetric value { color: #c9d1d9 !important; }
    .css-1d391kg { background-color: #161b22; }
    </style>
""", unsafe_allow_html=True)

# ─── Data Loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_and_process_data():
    raw_data = core.generate_data()
    # Apply Gale-Shapley allocation for the most recent year (2023)
    latest_data = raw_data[raw_data["year"] == 2023].copy()
    gs_data = core.gale_shapley_allocation(latest_data)
    
    # Merge GS results back into the main dataset for the latest year
    full_data = raw_data.merge(
        gs_data[["district", "target_credit", "credit_gap", "bank_score", 
                 "district_score", "potential_credit_cr", "post_gs_credit", 
                 "post_gs_cd", "gs_improvement"]], 
        on="district", how="left"
    )
    return full_data

df = load_and_process_data()
latest_year = 2023

# ─── Sidebar Navigation ────────────────────────────────────────────────────────
st.sidebar.title("🏦 CD Ratio Simulator")
st.sidebar.markdown("---")

districts = sorted(df["district"].unique())
selected_district = st.sidebar.selectbox("Select District", districts, index=districts.index("Paschim Medinipur"))

st.sidebar.markdown("---")
st.sidebar.info(
    "**Core Engine:**\n\n"
    "Data: Synthetic RBI BSR\n\n"
    "Matching: Gale-Shapley Algorithm"
)

# ─── Main Dashboard ────────────────────────────────────────────────────────────
st.title(f"Macroeconomic Dashboard: {selected_district}")

# Extract current district data
d_data_all_years = df[df["district"] == selected_district].sort_values("year")
d_data_latest = d_data_all_years[d_data_all_years["year"] == latest_year].iloc[0]

# Metrics Row
col1, col2, col3, col4 = st.columns(4)
status_label, status_color = core.cd_status(d_data_latest["cd_ratio"])

col1.metric("CD Ratio (2023)", f"{d_data_latest['cd_ratio']:.1f}%", 
            delta=f"{d_data_latest['cd_ratio'] - d_data_all_years[d_data_all_years['year'] == 2022].iloc[0]['cd_ratio']:.1f}%")
col2.metric("Total Deposits", f"₹{d_data_latest['deposits_cr']:,.0f} Cr")
col3.metric("Deployed Credit", f"₹{d_data_latest['credit_cr']:,.0f} Cr")
col4.metric("Status", status_label)

st.markdown("---")

# ─── Tabs for Deep Dive ────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🗺️ Geographic Overview", 
    "⚡ Allocation Engine", 
    "🛠️ Sandbox Mode", 
    "📄 Export Report"
])

with tab1:
    colA, colB = st.columns([3, 2])
    
    with colA:
        st.subheader("Statewide Distribution")
        # Interactive Plotly Map
        latest_df = df[df["year"] == latest_year]
        fig_map = px.scatter_mapbox(
            latest_df, lat="lat", lon="lon", hover_name="district",
            size="deposits_cr", color="cd_ratio",
            color_continuous_scale=[(0, "#E74C3C"), (0.4, "#E67E22"), (0.6, "#F1C40F"), (1, "#27AE60")],
            range_color=[30, 80], zoom=5.5, center={"lat": 24.0, "lon": 88.0},
            mapbox_style="carto-darkmatter", height=500
        )
        fig_map.update_layout(margin={"r":0,"t":0,"l":0,"b":0})
        st.plotly_chart(fig_map, use_container_width=True)
        
    with colB:
        st.subheader("Time Series Trend")
        fig_ts = px.line(
            d_data_all_years, x="year", y="cd_ratio", markers=True,
            line_shape="spline", color_discrete_sequence=["#58a6ff"]
        )
        fig_ts.add_hline(y=60, line_dash="dash", line_color="#27AE60", annotation_text="Target 60%")
        fig_ts.update_layout(height=500, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_ts, use_container_width=True)

with tab2:
    st.subheader("Gale-Shapley Market Matching")
    st.write("This engine treats capital allocation as a two-sided matching problem between fragmented deposit liquidity and district-level MSME/Agri credit demand.")
    
    gc1, gc2, gc3 = st.columns(3)
    gc1.metric("Algorithm Recommended Infusion", f"₹{d_data_latest['potential_credit_cr']:,.0f} Cr")
    gc2.metric("Projected New CD Ratio", f"{d_data_latest['post_gs_cd']:.1f}%", delta=f"+{d_data_latest['gs_improvement']:.1f}%")
    gc3.metric("Bank Preference Score", f"{d_data_latest['bank_score']:.0f}/100")
    
    st.markdown("### Suggested Policy Interventions")
    peers = core.get_peers(df, selected_district, latest_year)
    policies = core.generate_policies(selected_district, d_data_latest, d_data_latest, peers)
    
    for p in policies:
        with st.expander(f"{p['priority']} - {p['category']}", expanded=True):
            st.write(f"**Action:** {p['action']}")
            st.write(f"**Impact:** {p['impact']}")
            st.caption(f"Ref: {p['policy_ref']}")

with tab3:
    st.subheader("Economic Sandbox")
    st.write("Manually adjust macroeconomic variables to simulate immediate CD ratio impacts without running the full Gale-Shapley algorithm.")
    
    sc1, sc2 = st.columns(2)
    with sc1:
        sim_dep = st.slider("Simulate Total Deposits (₹ Cr)", min_value=1000, max_value=100000, value=int(d_data_latest['deposits_cr']), step=1000)
        sim_cred = st.slider("Simulate Deployed Credit (₹ Cr)", min_value=500, max_value=80000, value=int(d_data_latest['credit_cr']), step=500)
    
    with sc2:
        sim_cd = (sim_cred / sim_dep) * 100 if sim_dep > 0 else 0
        st.metric("Simulated CD Ratio", f"{sim_cd:.1f}%")
        
        if sim_cd < 40:
            st.error("⚠️ Severe Liquidity Trap Detected. Massive capital flight occurring.")
        elif sim_cd >= 60:
            st.success("✅ Healthy capital absorption. Meets RBI targets.")
        else:
            st.warning("⚠️ Below optimal utilization. Needs targeted MSME intervention.")

with tab4:
    st.subheader("Generate Executive Report")
    st.write("Compile current data, Gale-Shapley outputs, and policy recommendations into a heavily formatted PDF report suitable for regulatory or academic review.")
    
    if st.button("Generate PDF Report Card", type="primary"):
        with st.spinner("Compiling data, rendering matplotlib assets, and building PDF..."):
            try:
                pdf_bytes = pdf_export.generate_pdf(
                    district=selected_district,
                    row=d_data_latest,
                    ts_data=d_data_all_years,
                    peers=peers,
                    policies=policies,
                    gs_row=d_data_latest,
                    all_data=latest_df,
                    year=latest_year
                )
                
                st.success("Report generated successfully!")
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"{selected_district.replace(' ', '_')}_Macro_Report_2023.pdf",
                    mime="application/pdf"
                )
            except Exception as e:
                st.error(f"An error occurred during PDF generation: {e}")