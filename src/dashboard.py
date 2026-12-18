import io
import xml.etree.ElementTree as ET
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

DATASETS = {
    "Yeni: CSV veri seti (436 kayıt, 80 soru)": Path("benchmark_results.csv"),
    "Eski: Excel veri seti (830 döküman)": Path("benchmark_results_excel.csv"),
}
st.sidebar.header("Veri Seti")
dataset_label = st.sidebar.radio("Gösterilecek sonuçlar", list(DATASETS.keys()))
RESULTS_CSV = DATASETS[dataset_label]

if dataset_label.startswith("Yeni"):
    st.caption("SmartestQA CSV veri seti (436 kayıt, 80 soru, 6 chunk ayarı, 3 tekrar, `BAAI/bge-m3` 1024-d vektörler)")
else:
    st.caption("SmartestQA Excel veri seti (830 döküman, 6 chunk ayarı, `BAAI/bge-m3` 1024-d vektörler)")
    st.warning("Eski sonuçlar farklı veri seti ve farklı doğru-cevap yöntemiyle üretildi; yeni sonuçlarla doğrudan karşılaştırılamaz.")

if not RESULTS_CSV.exists():
    st.warning("`benchmark_results.csv` henüz bulunamadı. Önce terminalde `python src/cli.py run` komutunu çalıştırın.")
    st.stop()

df = pd.read_csv(RESULTS_CSV)

# Sol menüde filtreleme (Okunabilir etiketler + doğru sayısal sıralama)
CONFIG_LABELS = {
    "Tümü": "Tümü (Tüm Ayarları Karşılaştır)",
    "200t_ov0": "200 Token — Örtüşmesiz (Overlap Yok)",
    "200t_ov20": "200 Token — %10 Örtüşmeli (20 Token Overlap)",
    "500t_ov0": "500 Token — Örtüşmesiz (Overlap Yok)",
    "500t_ov50": "500 Token — %10 Örtüşmeli (50 Token Overlap)",
    "1000t_ov0": "1000 Token — Örtüşmesiz (Overlap Yok)",
    "1000t_ov100": "1000 Token — %10 Örtüşmeli (100 Token Overlap)",
}

# Sayısal olarak 200 -> 500 -> 1000 sırasıyla diz
ordered_keys = [
    k for k in ["200t_ov0", "200t_ov20", "500t_ov0", "500t_ov50", "1000t_ov0", "1000t_ov100"]
    if k in df["Config"].unique()
]
configs = ["Tümü"] + ordered_keys

st.sidebar.header("Filtreler")
selected_config = st.sidebar.selectbox(
    "Chunk Ayarı Seç",
    configs,
    format_func=lambda x: CONFIG_LABELS.get(x, x),
)

# Chunk ayarı filtresi
if selected_config != "Tümü":
    df_filtered = df[df["Config"] == selected_config].copy()
else:
    df_filtered = df.copy()

# Grafiklerle birebir eşleşen sabit renk paleti
DB_COLORS = {
    "PGVector": "#636EFA",
    "Qdrant": "#EF553B",
    "ChromaDB": "#00CC96",
}

available_dbs = ["PGVector", "Qdrant", "ChromaDB"]

# Seçim durumunu session_state içinde tut
if "selected_dbs" not in st.session_state:
    st.session_state.selected_dbs = available_dbs.copy()

st.sidebar.markdown("### Veritabanı Seç")

for db in available_dbs:
    if db not in df["Veritabanı"].unique():
        continue

    color = DB_COLORS[db]
    is_selected = db in st.session_state.selected_dbs

    col_label, col_btn = st.sidebar.columns([2.2, 1.1])

    with col_label:
        if is_selected:
            st.markdown(
                f"""
                <div style="
                    display:flex; align-items:center; gap:8px;
                    padding:6px 10px; border-radius:8px;
                    background-color:{color}22; border:1px solid {color};
                    color:#ffffff; font-size:14px; font-weight:600;
                    margin-top:2px;">
                    <span style="width:10px; height:10px; border-radius:50%; background:{color}; display:inline-block;"></span>
                    <span>{db}</span>
                    <span style="color:{color}; margin-left:auto;">✓</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div style="
                    display:flex; align-items:center; gap:8px;
                    padding:6px 10px; border-radius:8px;
                    background-color:#ffffff0a; border:1px solid #444;
                    color:#888; font-size:14px;
                    margin-top:2px;">
                    <span style="width:10px; height:10px; border-radius:50%; background:#555; display:inline-block;"></span>
                    <span>{db}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_btn:
        if is_selected:
            if st.button("Kaldır", key=f"rm_{db}", use_container_width=True):
                st.session_state.selected_dbs.remove(db)
                st.rerun()
        else:
            if st.button("Ekle", key=f"add_{db}", use_container_width=True):
                st.session_state.selected_dbs.append(db)
                st.rerun()

selected_dbs = st.session_state.selected_dbs

if not selected_dbs:
    st.warning("Lütfen sol menüden en az bir veritabanı ekleyin.")
    st.stop()

df_filtered = df_filtered[df_filtered["Veritabanı"].isin(selected_dbs)].copy()

# --- Sol Panel: Dışa Aktarım Butonları (INT-02) ---
st.sidebar.divider()
st.sidebar.markdown("### Dışa Aktar (INT-02)")

# 1. CSV
csv_bytes = df_filtered.to_csv(index=False).encode("utf-8-sig")
st.sidebar.download_button(
    label="CSV İndir",
    data=csv_bytes,
    file_name="ragbench_results.csv",
    mime="text/csv",
    use_container_width=True,
)

# 2. XLSX
excel_buf = io.BytesIO()
with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
    df_filtered.to_excel(writer, index=False, sheet_name="Results")
st.sidebar.download_button(
    label="XLSX İndir",
    data=excel_buf.getvalue(),
    file_name="ragbench_results.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    use_container_width=True,
)

# 3. JSON
json_bytes = df_filtered.to_json(orient="records", force_ascii=False, indent=2).encode("utf-8")
st.sidebar.download_button(
    label="JSON İndir",
    data=json_bytes,
    file_name="ragbench_results.json",
    mime="application/json",
    use_container_width=True,
)

# 4. XML
xml_root = ET.Element("results")
for _, row in df_filtered.iterrows():
    rec = ET.SubElement(xml_root, "record")
    for col in df_filtered.columns:
        tag = str(col).replace(" ", "_").replace("(", "").replace(")", "").replace("@", "_at_")
        el = ET.SubElement(rec, tag)
        el.text = str(row[col])
xml_bytes = ET.tostring(xml_root, encoding="utf-8", xml_declaration=True)
st.sidebar.download_button(
    label="XML İndir",
    data=xml_bytes,
    file_name="ragbench_results.xml",
    mime="application/xml",
    use_container_width=True,
)

# Şirket hedefleri
if "p95 Arama (ms)" in df_filtered.columns:
    target_cols = st.columns(2)
    best_recall = df_filtered["R@5"].max()
    worst_p95 = df_filtered["p95 Arama (ms)"].max()
    target_cols[0].metric("Recall@5 hedefi (>= 0.80)", f"{best_recall:.3f}", "ulaşıldı" if best_recall >= 0.80 else "ulaşılamadı")
    target_cols[1].metric("p95 hedefi (< 300 ms)", f"{worst_p95:.1f} ms", "sağlandı" if worst_p95 < 300 else "aşıldı")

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
        color_discrete_map=DB_COLORS,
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
        color_discrete_map=DB_COLORS,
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
    color_discrete_map=DB_COLORS,
    facet_col="Config" if selected_config == "Tümü" and len(df_filtered["Config"].unique()) <= 3 else None,
    barmode="group",
    title="Arama Doğruluk Skorları (Yüksek olan daha iyi)",
    template="plotly_dark",
)
fig_acc.update_layout(yaxis_range=[0, 1.0])
st.plotly_chart(fig_acc, use_container_width=True)

st.subheader("Tüm Deney Sonuçları")
st.dataframe(df_filtered, use_container_width=True, hide_index=True)