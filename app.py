# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# =========================================================
# Page Config
# =========================================================
st.set_page_config(page_title="CartIQ Dashboard", page_icon="🛒", layout="wide")

# =========================================================
# Global Styles (dark + larger text + non-merging KPI tiles)
# =========================================================
st.markdown("""
<style>
/* App BG and text */
.main, .block-container { background: #0e1117 !important; }
h1, h2, h3, h4, h5, h6, p, span, label, div { color: #e8e8e8 !important; }

/* Title */
.cartiq-title {
  text-align:center; font-size:48px; line-height:1.2;
  margin: 6px 0 18px 0; font-weight: 800;
}

/* Sections */
.section-header {
  display:flex; align-items:center; gap:10px; margin: 16px 0 8px 0;
  font-size:24px; font-weight:800;
}
.section-header .icon { font-size:24px; }

/* KPI cards (non-merging) */
.kpi-wrap { margin-bottom: 12px; }
.kpi-card {
  border-radius: 18px; padding: 22px 24px; color: #fff;
  display:flex; align-items:center; justify-content:space-between;
  box-shadow: 0 8px 22px rgba(0,0,0,0.35); font-weight:700;
  width: 100%; min-height: 92px;
}
.kpi-title { font-size:20px; opacity:.95; margin-bottom:8px; }
.kpi-value { font-size:30px; letter-spacing:0.4px; }
.kpi-blue   { background:#2d6cdf; }
.kpi-green  { background:#2ea44f; }
.kpi-purple { background:#7c4dff; }
.kpi-cyan   { background:#10b6c5; }
.kpi-orange { background:#ff9800; }
.kpi-red    { background:#e25252; }

/* Dataframe tweaks */
[data-testid="stDataFrame"] div { color: #e6e6e6 !important; }

/* Spacing helper */
.mb-xxs { margin-bottom: 6px; }
.mb-xs  { margin-bottom: 10px; }
.mb-sm  { margin-bottom: 14px; }
.mb-md  { margin-bottom: 20px; }
.mb-lg  { margin-bottom: 26px; }
</style>
""", unsafe_allow_html=True)

# =========================================================
# Title
# =========================================================
st.markdown("<h1 class='cartiq-title'>🛒 CartIQ Dashboard</h1>", unsafe_allow_html=True)

# =========================================================
# Helpers
# =========================================================
def pick_col(cols, candidates):
    """Return first existing column from candidates or None."""
    for c in candidates:
        if c in cols:
            return c
    return None

def build_revenue(df, qty_col, unit_col, price_col):
    """
    Create a numeric Revenue column:
    - Prefer Quantity * UnitPrice
    - Else Quantity * Price (assume Price is unit)
    - Else use Price as line total
    """
    if qty_col is not None and unit_col is not None:
        rev = df[qty_col].astype(float) * df[unit_col].astype(float)
    elif qty_col is not None and price_col is not None:
        rev = df[qty_col].astype(float) * df[price_col].astype(float)
    elif price_col is not None:
        rev = df[price_col].astype(float)
    else:
        st.error("Couldn't derive revenue. Need (Quantity × UnitPrice) or a Price column.")
        st.stop()
    return rev

def compute_rfm(df, cust_col, date_col):
    """Compute Recency, Frequency, Monetary by customer."""
    reference_date = df[date_col].max()
    invoice_col = pick_col(df.columns, ["Invoice", "InvoiceNo", "Invoice No"])
    if invoice_col:
        freq_agg = (invoice_col, "nunique")
    else:
        freq_agg = (cust_col, "size")  # fallback: row count per customer

    rfm = df.groupby(cust_col).agg(
        Recency   = (date_col, lambda x: (reference_date - x.max()).days),
        Frequency = freq_agg,
        Monetary  = ("Revenue", "sum")
    ).reset_index()
    return rfm

def assign_segment(row, hi_monetary=1000):
    if row['Recency'] < 30 and row['Frequency'] > 20 and row['Monetary'] > hi_monetary:
        return 'VIP'
    elif row['Recency'] < 60 and row['Frequency'] > 10:
        return 'Loyal'
    elif row['Recency'] > 180:
        return 'Lost'
    elif row['Recency'] > 90:
        return 'At Risk'
    else:
        return 'New'

def rfm_matrix(df_rfm):
    """Build a Recency×Frequency heatmap of avg Monetary."""
    # Bin recency (days) and frequency into quantiles for a readable matrix
    try:
        df = df_rfm.copy()
        df["R_bin"] = pd.qcut(df["Recency"], 5, labels=["R1","R2","R3","R4","R5"])
        df["F_bin"] = pd.qcut(df["Frequency"].rank(method="first"), 5, labels=["F1","F2","F3","F4","F5"])
        pivot = df.pivot_table(index="R_bin", columns="F_bin", values="Monetary", aggfunc="mean")
        pivot = pivot.sort_index(ascending=True)
        return pivot
    except Exception:
        return None

def build_cohort_retention(df, cust_col, date_col):
    """Cohort retention heatmap: month 0..n vs retention %."""
    d = df[[cust_col, date_col]].copy()
    d["InvoiceMonth"] = d[date_col].dt.to_period("M").dt.to_timestamp()
    # first purchase month per customer
    cohort = d.groupby(cust_col)["InvoiceMonth"].min().reset_index()
    cohort.columns = [cust_col, "CohortMonth"]
    d = d.merge(cohort, on=cust_col, how="left")
    d["CohortIndex"] = ((d["InvoiceMonth"].dt.year - d["CohortMonth"].dt.year) * 12
                        + (d["InvoiceMonth"].dt.month - d["CohortMonth"].dt.month))
    # customers per cohort & index
    cohort_pivot = (d.groupby(["CohortMonth", "CohortIndex"])[cust_col]
                    .nunique().reset_index())
    cohort_counts = (cohort_pivot.pivot_table(index="CohortMonth", columns="CohortIndex",
                                              values=cust_col))
    cohort_sizes = cohort_counts.iloc[:,0]  # month 0 size
    retention = cohort_counts.divide(cohort_sizes, axis=0).round(3)
    return retention

# =========================================================
# Sidebar (Uploader + Filters)
# =========================================================
st.sidebar.header("⚙️ Controls")
uploaded = st.sidebar.file_uploader("📂 Upload CSV/XLSX", type=["csv", "xlsx"])

if uploaded is None:
    st.info("Upload a dataset to load the dashboard.")
    st.stop()

# Load file
df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
df.columns = [c.strip() for c in df.columns]

# Detect core columns (robust to variations)
date_col     = pick_col(df.columns, ["InvoiceDate", "Invoice Date", "Date"])
invoice_col  = pick_col(df.columns, ["Invoice", "InvoiceNo", "Invoice No"])
qty_col      = pick_col(df.columns, ["Quantity", "Qty"])
unit_col     = pick_col(df.columns, ["UnitPrice", "Unit Price", "Unit_Price"])
price_col    = pick_col(df.columns, ["Price", "LineAmount", "Amount"])
cust_col     = pick_col(df.columns, ["Customer ID", "CustomerID", "Customer_Id"])
country_col  = pick_col(df.columns, ["Country"])
desc_col     = pick_col(df.columns, ["Description", "ItemDescription", "Item Description"])
stock_col    = pick_col(df.columns, ["StockCode", "SKU", "ItemCode"])

# Validate minimum set
missing = [n for n,v in {"InvoiceDate":date_col, "Customer ID":cust_col, "Country":country_col}.items() if v is None]
if missing:
    st.error(f"Missing required columns: {missing}")
    st.stop()

# Convert types, drop NA customers/dates
df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
df = df.dropna(subset=[cust_col, date_col])

# Build Revenue
df["Revenue"] = build_revenue(df, qty_col, unit_col, price_col)

# Sidebar Filters (no date range per your request)
if country_col:
    all_countries = sorted(df[country_col].dropna().unique().tolist())
    sel_countries = st.sidebar.multiselect("🌍 Select Countries", all_countries, default=all_countries)
    df = df[df[country_col].isin(sel_countries)]

# Compute RFM & Segments AFTER filters
rfm = compute_rfm(df, cust_col, date_col)
rfm["Segment"] = rfm.apply(assign_segment, axis=1)
segment_order = ["New", "Loyal", "VIP", "At Risk", "Lost"]
existing_segments = [s for s in segment_order if s in rfm["Segment"].unique().tolist()]
sel_segments = st.sidebar.multiselect("🧩 Select Segments", existing_segments, default=existing_segments)
rfm = rfm[rfm["Segment"].isin(sel_segments)]

# Make a filtered df by customer segment selection for visuals
seg_customers = set(rfm[cust_col])
df_vis = df[df[cust_col].isin(seg_customers)].copy()

# =========================================================
# KPI Cards
# =========================================================
total_revenue   = float(df_vis["Revenue"].sum())
total_customers = int(rfm[cust_col].nunique())
vip_cnt   = int((rfm["Segment"] == "VIP").sum())
loyal_cnt = int((rfm["Segment"] == "Loyal").sum())
new_cnt   = int((rfm["Segment"] == "New").sum())
risk_cnt  = int((rfm["Segment"] == "At Risk").sum())
lost_cnt  = int((rfm["Segment"] == "Lost").sum())

st.markdown(f"""
<div class="section-header"><span class="icon">📊</span><span>Key Metrics</span></div>
""", unsafe_allow_html=True)

# Row 1
c1,c2,c3,c4 = st.columns(4, gap="large")
with c1:
    st.markdown(f"""
    <div class="kpi-wrap">
      <div class="kpi-card kpi-blue">
        <div>
          <div class="kpi-title">💰 Total Revenue</div>
          <div class="kpi-value">{total_revenue:,.0f}</div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""
    <div class="kpi-wrap">
      <div class="kpi-card kpi-green">
        <div>
          <div class="kpi-title">👥 Total Customers</div>
          <div class="kpi-value">{total_customers:,}</div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""
    <div class="kpi-wrap">
      <div class="kpi-card kpi-purple">
        <div>
          <div class="kpi-title">⭐ VIP Customers</div>
          <div class="kpi-value">{vip_cnt:,}</div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""
    <div class="kpi-wrap">
      <div class="kpi-card kpi-cyan">
        <div>
          <div class="kpi-title">✅ Loyal Customers</div>
          <div class="kpi-value">{loyal_cnt:,}</div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

# Row 2
c5,c6,c7 = st.columns(3, gap="large")
with c5:
    st.markdown(f"""
    <div class="kpi-wrap">
      <div class="kpi-card kpi-green">
        <div>
          <div class="kpi-title">🆕 New Customers</div>
          <div class="kpi-value">{new_cnt:,}</div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)
with c6:
    st.markdown(f"""
    <div class="kpi-wrap">
      <div class="kpi-card kpi-orange">
        <div>
          <div class="kpi-title">⚠️ At Risk</div>
          <div class="kpi-value">{risk_cnt:,}</div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)
with c7:
    st.markdown(f"""
    <div class="kpi-wrap">
      <div class="kpi-card kpi-red">
        <div>
          <div class="kpi-title">❌ Lost Customers</div>
          <div class="kpi-value">{lost_cnt:,}</div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

# =========================================================
# Customer Journey Funnel
# =========================================================
st.markdown(f"""
<div class="section-header"><span class="icon">🪄</span><span>Customer Segment Analysis</span></div>
""", unsafe_allow_html=True)

funnel_counts = pd.Series({
    "New": new_cnt, "Loyal": loyal_cnt, "VIP": vip_cnt, "At Risk": risk_cnt, "Lost": lost_cnt
}).reindex(segment_order).dropna().reset_index()
funnel_counts.columns = ["Stage","Count"]
fig_funnel = go.Figure(go.Funnel(y=funnel_counts["Stage"], x=funnel_counts["Count"], textinfo="value+percent previous"))
fig_funnel.update_layout(template="plotly_dark", showlegend=False)
st.plotly_chart(fig_funnel, use_container_width=True)

# =========================================================
# Revenue Trend Over Time (Monthly)
# =========================================================
st.markdown(f"""
<div class="section-header"><span class="icon">📈</span><span>Revenue Trend Over Time</span></div>
""", unsafe_allow_html=True)

rev_ts = df_vis.groupby(df_vis[date_col].dt.to_period("M"))["Revenue"].sum().reset_index()
rev_ts[date_col] = rev_ts[date_col].astype(str)
fig_line = px.line(rev_ts, x=date_col, y="Revenue", markers=True, template="plotly_dark")
fig_line.update_layout(xaxis_title="", yaxis_title="Revenue")
st.plotly_chart(fig_line, use_container_width=True)

# =========================================================
# Average Revenue by Segment (Heatmap)
# =========================================================
st.markdown(f"""
<div class="section-header"><span class="icon">💵</span><span>Average Revenue by Segment</span></div>
""", unsafe_allow_html=True)

avg_monetary = rfm.groupby("Segment")["Monetary"].mean().reindex(segment_order).dropna()
heat_df = pd.DataFrame([avg_monetary.values], columns=avg_monetary.index, index=["Avg Monetary"])
fig_heat = px.imshow(heat_df, text_auto=True, template="plotly_dark", color_continuous_scale="Viridis", aspect="auto")
st.plotly_chart(fig_heat, use_container_width=True)

# =========================================================
# RFM Matrix (Recency x Frequency → Avg Monetary)
# =========================================================
st.markdown(f"""
<div class="section-header"><span class="icon">🧭</span><span>RFM Matrix</span></div>
""", unsafe_allow_html=True)

rfm_pivot = rfm_matrix(rfm)
if rfm_pivot is not None:
    fig_rfm = px.imshow(rfm_pivot, text_auto=True, template="plotly_dark",
                        color_continuous_scale="Plasma", aspect="auto")
    fig_rfm.update_layout(xaxis_title="Frequency Bin", yaxis_title="Recency Bin (days)")
    st.plotly_chart(fig_rfm, use_container_width=True)
else:
    st.info("Not enough variation to build RFM matrix.")

# =========================================================
# Segment Share Over Time (stacked area)
# =========================================================
st.markdown(f"""
<div class="section-header"><span class="icon">🧩</span><span>Segment Share Over Time</span></div>
""", unsafe_allow_html=True)

# Map customers to segment & build monthly counts
cust_to_seg = dict(zip(rfm[cust_col], rfm["Segment"]))
df_seg = df_vis.copy()
df_seg["Segment"] = df_seg[cust_col].map(cust_to_seg)
seg_month = (df_seg.groupby([df_seg[date_col].dt.to_period("M"), "Segment"])[cust_col]
             .nunique().reset_index())
seg_month[date_col] = seg_month[date_col].astype(str)
fig_area = px.area(seg_month, x=date_col, y=cust_col, color="Segment",
                   template="plotly_dark", category_orders={"Segment": segment_order})
fig_area.update_layout(yaxis_title="Unique Customers", xaxis_title="")
st.plotly_chart(fig_area, use_container_width=True)

# =========================================================
# Cohort Retention Heatmap
# =========================================================
st.markdown(f"""
<div class="section-header"><span class="icon">🗓️</span><span>Cohort Retention</span></div>
""", unsafe_allow_html=True)

try:
    retention = build_cohort_retention(df_vis, cust_col, date_col)
    if isinstance(retention, pd.DataFrame) and retention.shape[0] > 0:
        fig_cohort = px.imshow(retention, text_auto=True, template="plotly_dark",
                               color_continuous_scale="Viridis", aspect="auto",
                               labels=dict(x="Months Since First Purchase",
                                           y="Cohort (First Purchase Month)",
                                           color="Retention"))
        st.plotly_chart(fig_cohort, use_container_width=True)
    else:
        st.info("Not enough data to compute cohort retention.")
except Exception:
    st.info("Cohort retention could not be computed on this dataset.")

# =========================================================
# Top Products by Revenue
# =========================================================
st.markdown(f"""
<div class="section-header"><span class="icon">🏆</span><span>Top Products by Revenue</span></div>
""", unsafe_allow_html=True)

prod_col = desc_col if desc_col else (stock_col if stock_col else None)
if prod_col:
    top_prod = (df_vis.groupby(prod_col)["Revenue"].sum()
                .sort_values(ascending=False).head(15).reset_index())
    fig_bar = px.bar(top_prod, x="Revenue", y=prod_col, orientation="h", template="plotly_dark")
    fig_bar.update_layout(yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig_bar, use_container_width=True)
else:
    st.info("No product/description column found to show top products.")

# =========================================================
# Segment Performance Table + Downloads
# =========================================================
st.markdown(f"""
<div class="section-header"><span class="icon">📋</span><span>Segment Performance Table</span></div>
""", unsafe_allow_html=True)

segment_table = rfm.groupby("Segment").agg(
    Recency   = ("Recency", "mean"),
    Frequency = ("Frequency", "mean"),
    Monetary  = ("Monetary", "mean"),
    Customers = (cust_col, "nunique")
).reindex(segment_order).dropna(how="all").round(2).reset_index()
st.dataframe(segment_table, use_container_width=True)

# Download buttons
seg_csv = segment_table.to_csv(index=False).encode("utf-8")
rfm_csv = rfm.to_csv(index=False).encode("utf-8")
c_dl1, c_dl2 = st.columns(2)
with c_dl1:
    st.download_button("⬇️ Download Segment Table (CSV)", seg_csv, file_name="segment_performance.csv", mime="text/csv")
with c_dl2:
    st.download_button("⬇️ Download RFM Table (CSV)", rfm_csv, file_name="rfm_table.csv", mime="text/csv")

# =========================================================
# Raw Data Preview
# =========================================================
st.markdown(f"""
<div class="section-header"><span class="icon">🗂️</span><span>Preview Raw Data (first 50 rows)</span></div>
""", unsafe_allow_html=True)

show_cols = [c for c in [invoice_col, stock_col, desc_col, qty_col, date_col, unit_col, price_col, cust_col, country_col, "Revenue"] if c]
st.dataframe(df_vis[show_cols].head(50), use_container_width=True)
