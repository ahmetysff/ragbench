from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="RagBench — Tam Ölçekli Benchmark Paneli",
    page_icon="📊",
    layout="wide",
)

st.title("📊 RagBench: Vektör Veritabanı & Chunk Stratejisi Paneli")
st.caption("SmartestQA veri seti (830 döküman, 6 chunk ayarı, `BAAI/bge-m3` 1024-d vektörler)")

RESULTS_CSV = Path("benchmark_results.csv")

if not RESULTS_CSV.exists():
    st.warning("`benchmark_results.csv` henüz bulunamadı. Önce terminalde `python src/runner.py` komutunu çalıştırın.")
    st.stop()

df = pd.read_csv(RESULTS_CSV)

# Sol menüde filtreleme
st.sidebar.header("Filtreler")
configs = ["Tümü"] + sorted(df["Config"].unique().tolist())
selected_config = st.sidebar.selectbox("Chunk Ayarı Seç", configs)

if selected_config != "Tümü":
    df_filtered = df[df["Config"] == selected_config].copy()
else:
    df_filtered = df.copy()

# Üst özet kartları
fastest_search = df_filtered.loc[df_filtered["Ort. Arama (ms)"].idxmin()]
fastest_write = df_filtered.loc[df_filtered["Yazma (sn)"].idxmin()]
best_mrr = df_filtered["MRR"].max()
best_r5 = df_filtered["R@5"].max()

col1, col2, col3, col4 = st.columns(4)
col1.metric("En Hızlı Arama", f"{fastest_search['Veritabanı']}", f"{fastest_search['Ort. Arama (ms)']} ms")
col2.metric("En Hızlı Yazma", f"{fastest_write['Veritabanı']}", f"{fastest_write['Yazma (sn)']} sn")
col3.metric("En Yüksek MRR", f"{best_mrr:.3f}", selected_config)
col4.metric("En Yüksek Recall@5", f"{best_r5:.3f}", selected_config)

st.divider()

# Karşılaştırma grafikleri
left, right = st.columns(2)

with left:
    fig_write = px.bar(
        df_filtered,
        x="Config" if selected_config == "Tümü" else "Veritabanı",
        y="Yazma (sn)",
        color="Veritabanı",
        barmode="group",
        text="Yazma (sn)",
        title="Toplu Yazma Süresi (sn) — Düşük olan daha iyi",
        template="plotly_dark",
    )
    fig_write.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    st.plotly_chart(fig_write, use_container_width=True)

with right:
    fig_search = px.bar(
        df_filtered,
        x="Config" if selected_config == "Tümü" else "Veritabanı",
        y="Ort. Arama (ms)",
        color="Veritabanı",
        barmode="group",
        text="Ort. Arama (ms)",
        title="Ortalama Arama Gecikmesi (ms) — Düşük olan daha iyi",
        template="plotly_dark",
    )
    fig_search.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    st.plotly_chart(fig_search, use_container_width=True)

# Doğruluk metrikleri
st.subheader("Doğruluk Metrikleri (P@5, R@5, MRR)")
df_acc = df_filtered.melt(
    id_vars=["Config", "Veritabanı"],
    value_vars=["P@5", "R@5", "MRR"],
    var_name="Metrik",
    value_name="Skor",
)
fig_acc = px.bar(
    df_acc,
    x="Metrik",
    y="Skor",
    color="Veritabanı",
    facet_col="Config" if selected_config == "Tümü" and len(df_filtered["Config"].unique()) <= 3 else None,
    barmode="group",
    title="Arama Doğruluk Skorları (Yüksek olan daha iyi)",
    template="plotly_dark",
)
fig_acc.update_layout(yaxis_range=[0, 1.0])
st.plotly_chart(fig_acc, use_container_width=True)

st.subheader("Tüm Deney Sonuçları")
st.dataframe(df_filtered, use_container_width=True, hide_index=True)