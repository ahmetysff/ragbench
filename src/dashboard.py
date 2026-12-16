import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="RagBench — Vektör Veritabanı Karşılaştırması",
    page_icon="📊",
    layout="wide",
)

# Koyu tema uyumlu başlık ve açıklama
st.title("📊 RagBench: Vektör Veritabanı Benchmark Paneli")
st.caption("SmartestQA veri seti (150 döküman, `chunk_size=200`, `overlap=0`, `BAAI/bge-m3` 1024-d vektörler)")

# runner.py çıktısından elde edilen sonuçlar
BENCHMARK_RESULTS = [
    {"Veritabanı": "PGVector", "Yazma (sn)": 6.6066, "Ort. Arama (ms)": 19.28, "P@5": 0.25, "R@5": 0.625, "MRR": 0.75},
    {"Veritabanı": "Qdrant", "Yazma (sn)": 0.1206, "Ort. Arama (ms)": 13.45, "P@5": 0.25, "R@5": 0.625, "MRR": 0.75},
    {"Veritabanı": "ChromaDB", "Yazma (sn)": 0.1697, "Ort. Arama (ms)": 5.44, "P@5": 0.25, "R@5": 0.625, "MRR": 0.75},
]

df = pd.DataFrame(BENCHMARK_RESULTS)

# Üst özet kartları
col1, col2, col3, col4 = st.columns(4)
col1.metric("En Hızlı Arama", "ChromaDB", "5.44 ms")
col2.metric("En Hızlı Yazma", "Qdrant", "0.1206 sn")
col3.metric("Ortalama MRR", "0.75", "Tümü Eşit")
col4.metric("Ortalama Recall@5", "0.625", "Tümü Eşit")

st.divider()

# Karşılaştırma grafikleri
left, right = st.columns(2)

with left:
    fig_write = px.bar(
        df,
        x="Veritabanı",
        y="Yazma (sn)",
        color="Veritabanı",
        text="Yazma (sn)",
        title="Toplu Yazma Süresi (sn) — Düşük olan daha iyi",
        template="plotly_dark",
    )
    fig_write.update_traces(texttemplate="%{text:.4f} sn", textposition="outside")
    st.plotly_chart(fig_write, use_container_width=True)

with right:
    fig_search = px.bar(
        df,
        x="Veritabanı",
        y="Ort. Arama (ms)",
        color="Veritabanı",
        text="Ort. Arama (ms)",
        title="Ortalama Arama Gecikmesi (ms) — Düşük olan daha iyi",
        template="plotly_dark",
    )
    fig_search.update_traces(texttemplate="%{text:.2f} ms", textposition="outside")
    st.plotly_chart(fig_search, use_container_width=True)

# Doğruluk metrikleri tablosu ve grafiği
st.subheader("Doğruluk Metrikleri (P@5, R@5, MRR)")
df_acc = df.melt(
    id_vars="Veritabanı",
    value_vars=["P@5", "R@5", "MRR"],
    var_name="Metrik",
    value_name="Skor",
)
fig_acc = px.bar(
    df_acc,
    x="Metrik",
    y="Skor",
    color="Veritabanı",
    barmode="group",
    text="Skor",
    title="Arama Doğruluk Skorları (Yüksek olan daha iyi)",
    template="plotly_dark",
)
fig_acc.update_traces(texttemplate="%{text:.3f}", textposition="outside")
fig_acc.update_layout(yaxis_range=[0, 1.0])
st.plotly_chart(fig_acc, use_container_width=True)

st.subheader("Ham Sonuç Tablosu")
st.dataframe(df, use_container_width=True, hide_index=True)