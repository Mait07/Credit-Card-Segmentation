"""
Credit Card Customer Segmentation: Streamlit dashboard
Run locally:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

from segmentation import (FEATURE_LABELS, FEATURES, PERSONAS, build_pipeline, clean,
                          engineer_features, load_raw, name_segments)

st.set_page_config(page_title="Credit Card Segmentation", page_icon="💳", layout="wide")
ORDER = ["Transactors", "Revolvers", "Cash-Advance Users", "Low-Activity"]
COLORS = dict(zip(ORDER, ["#4a6fa5", "#e4572e", "#29b36b", "#9b7fc8"]))


@st.cache_resource
def fit():
    raw = load_raw()
    df = clean(raw)
    feats = engineer_features(df)
    pipe = build_pipeline().fit(feats)
    labels = pipe.named_steps["kmeans"].labels_
    names = name_segments(feats, labels)
    feats = feats.assign(segment=pd.Series(labels).map(names).values)
    Z = pipe[:-1].transform(feats[FEATURES])
    pca = PCA(n_components=2, random_state=42).fit(Z)
    P = pca.transform(Z)
    feats["PC1"], feats["PC2"] = P[:, 0], P[:, 1]
    return raw, feats, pipe, names, pca


raw, feats, pipe, names, pca = fit()
medians = feats.groupby("segment")[FEATURES].median().loc[ORDER]

st.title("💳 Credit Card Customer Segmentation")
st.caption("K-Means on 10 behavioural KPIs from 8,950 cardholders → 4 personas with a targeted strategy for each")

tab_overview, tab_classify, tab_explore = st.tabs(["📌 Segment overview", "🔎 Classify a customer", "📊 Explore"])

# ---------------- overview ----------------
with tab_overview:
    counts = feats["segment"].value_counts().reindex(ORDER)
    cols = st.columns(4)
    for col, seg in zip(cols, ORDER):
        p = PERSONAS[seg]
        col.metric(f"{p['emoji']} {seg}", f"{counts[seg]:,}", f"{counts[seg] / len(feats):.0%} of customers",
                   delta_color="off")

    a, b = st.columns([1, 1.4])
    a.plotly_chart(px.pie(values=counts.values, names=counts.index, hole=0.5, color=counts.index,
                          color_discrete_map=COLORS, title="Segment sizes"), width="stretch")
    sample = feats.sample(4000, random_state=1)
    b.plotly_chart(px.scatter(sample, x="PC1", y="PC2", color="segment", opacity=0.6, category_orders={"segment": ORDER},
                              color_discrete_map=COLORS,
                              title=f"Customers in PCA space ({pca.explained_variance_ratio_.sum():.0%} of variance)")
                   .update_traces(marker_size=4), width="stretch")

    st.subheader("Segment profiles (median values)")
    z = (medians - feats[FEATURES].median()) / feats[FEATURES].std()
    hm = go.Figure(go.Heatmap(z=z.values, x=[FEATURE_LABELS[f] for f in FEATURES], y=ORDER,
                              text=medians.round(2).values, texttemplate="%{text}", colorscale="RdBu_r", zmid=0,
                              colorbar_title="vs overall"))
    hm.update_layout(height=320, margin=dict(t=10, b=10))
    st.plotly_chart(hm, width="stretch")

    st.subheader("Strategy by segment")
    for seg in ORDER:
        p = PERSONAS[seg]
        with st.expander(f"{p['emoji']} **{seg}**: {counts[seg]:,} customers"):
            st.write(p["desc"])
            st.success(f"**Recommended action:** {p['action']}")

# ---------------- classify ----------------
with tab_classify:
    st.write("Enter a customer's card behaviour (averaged over their tenure) to see which segment they fall into.")
    l, r = st.columns(2)
    with l:
        credit_limit = st.number_input("Credit limit ($)", 50, 30000, 4000, step=500)
        balance = st.number_input("Current balance ($)", 0, 20000, 1500, step=100)
        monthly_purchases = st.number_input("Monthly purchases ($)", 0, 5000, 60, step=10)
        monthly_cash = st.number_input("Monthly cash advance ($)", 0, 5000, 0, step=10)
        payment_to_min = st.slider("Payments ÷ minimum due", 0.0, 20.0, 1.2, 0.1,
                                   help="1 = pays only the minimum; higher = pays more")
    with r:
        purchases_freq = st.slider("Purchase frequency (share of months with purchases)", 0.0, 1.0, 0.6, 0.05)
        oneoff_share = st.slider("One-off share of purchases (vs instalments)", 0.0, 1.0, 0.5, 0.05)
        cash_adv_freq = st.slider("Cash advance frequency", 0.0, 1.0, 0.0, 0.05)
        prc_full = st.slider("% of months balance paid in full", 0.0, 1.0, 0.0, 0.05)

    cust = pd.DataFrame([{
        "monthly_purchases": monthly_purchases, "monthly_cash_advance": monthly_cash, "balance": balance,
        "credit_limit": credit_limit, "limit_usage": min(balance / credit_limit, 1.5),
        "payment_to_min": payment_to_min, "purchases_freq": purchases_freq, "oneoff_share": oneoff_share,
        "cash_adv_freq": cash_adv_freq, "prc_full_payment": prc_full,
    }])[FEATURES]

    dist = pipe.transform(cust)[0]  # distance to each centroid
    seg_dist = pd.Series(dist, index=[names[i] for i in range(len(dist))]).sort_values()
    seg = seg_dist.index[0]
    p = PERSONAS[seg]
    margin = seg_dist.iloc[1] - seg_dist.iloc[0]

    st.markdown("---")
    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.markdown(f"### {p['emoji']} {seg}")
        st.caption(f"Credit limit usage: {cust['limit_usage'][0]:.0%}")
        st.write(p["desc"])
        st.success(f"**Action:** {p['action']}")
        st.caption(f"Closest alternative: **{seg_dist.index[1]}** "
                   + ("(borderline customer)" if margin < 0.3 else "(clear fit)"))
    with c2:
        pct = lambda s: [(feats[f] <= s[f]).mean() for f in FEATURES]
        radar = go.Figure()
        radar.add_trace(go.Scatterpolar(r=pct(medians.loc[seg]), theta=[FEATURE_LABELS[f] for f in FEATURES],
                                        fill="toself", name=f"{seg} (median)", line_color=COLORS[seg], opacity=0.5))
        radar.add_trace(go.Scatterpolar(r=pct(cust.iloc[0]), theta=[FEATURE_LABELS[f] for f in FEATURES],
                                        fill="toself", name="This customer", line_color="#222"))
        radar.update_layout(polar=dict(radialaxis=dict(range=[0, 1], tickformat=".0%")), height=430,
                            title="Percentile vs all customers", margin=dict(t=50, b=20))
        st.plotly_chart(radar, width="stretch")

# ---------------- explore ----------------
with tab_explore:
    f = st.selectbox("Feature", FEATURES, format_func=FEATURE_LABELS.get)
    st.plotly_chart(px.box(feats, x="segment", y=f, color="segment", category_orders={"segment": ORDER},
                           color_discrete_map=COLORS, points=False, labels={f: FEATURE_LABELS[f]})
                    .update_layout(showlegend=False), width="stretch")
    out = raw.assign(segment=feats["segment"].values)
    st.dataframe(out.head(200), width="stretch")
    st.download_button("⬇️ Download all customers with segments (CSV)", out.to_csv(index=False),
                       "customers_with_segments.csv", "text/csv")

st.caption("Portfolio project · Data: Kaggle 'Credit Card Dataset for Clustering' · Full analysis in the notebook")
