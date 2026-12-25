import io
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
EXPORTS = ROOT / "exports"

TARGET_RECALL = 0.80
TARGET_P95_MS = 300.0

DB_COLORS = {
    "PGVector": "#636EFA",
    "PGVector-iterative": "#FFA15A",
    "Qdrant": "#EF553B",
    "ChromaDB": "#00CC96",
}
DESIGN_COLORS = {"Birleştirilmiş": "#B0B7C3", "Kayıt bazlı": "#2E86DE"}
DB_ORDER = ["PGVector", "PGVector-iterative", "Qdrant", "ChromaDB"]
SETTING_LABELS = {
    "200t_ov0": "200 / 0",
    "200t_ov20": "200 / 20",
    "500t_ov0": "500 / 0",
    "500t_ov50": "500 / 50",
    "1000t_ov0": "1000 / 0",
    "1000t_ov100": "1000 / 100",
}
SETTING_ORDER = list(SETTING_LABELS.values())
PG_DASH = {"PGVector-iterative": "dash"}
DESIGN_ORDER = ["Birleştirilmiş", "Kayıt bazlı"]

DATASETS = {
    "Yeni: CSV veri seti (436 kayıt, 80 soru)": ROOT / "benchmark_results.csv",
    "Eski: Excel veri seti": ROOT / "benchmark_results_excel.csv",
}

st.set_page_config(page_title="RagBench Paneli", page_icon="📊", layout="wide")

try:
    _ver = tuple(int(x) for x in st.__version__.split(".")[:2])
except ValueError:
    _ver = (0, 0)
STRETCH = {"width": "stretch"} if _ver >= (1, 50) else {"use_container_width": True}


def latest_export(pattern):
    files = sorted(EXPORTS.glob(pattern))
    if not files:
        return None, None
    return pd.read_csv(files[-1], encoding="utf-8-sig"), files[-1].name


def prepare_main(df):
    df = df.copy()
    df["Tasarım"] = df["Config"].str.startswith("rec_").map({True: "Kayıt bazlı", False: "Birleştirilmiş"})
    df["Ayar"] = df["Config"].str.replace("rec_", "", regex=False).map(SETTING_LABELS).fillna(df["Config"])
    df["Ayar"] = pd.Categorical(df["Ayar"], categories=SETTING_ORDER, ordered=True)
    df["Tasarım"] = pd.Categorical(df["Tasarım"], categories=DESIGN_ORDER, ordered=True)
    return df.sort_values(["Tasarım", "Ayar", "Veritabanı"])


def download_buttons(df, name, key):
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("CSV", df.to_csv(index=False).encode("utf-8-sig"), f"{name}.csv", "text/csv", key=f"{key}_csv")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Results")
    c2.download_button(
        "XLSX", buf.getvalue(), f"{name}.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"{key}_xlsx",
    )
    c3.download_button(
        "JSON", df.to_json(orient="records", force_ascii=False, indent=2).encode("utf-8"),
        f"{name}.json", "application/json", key=f"{key}_json",
    )
    root = ET.Element("results")
    for _, row in df.iterrows():
        rec = ET.SubElement(root, "record")
        for col in df.columns:
            tag = "".join(ch if ch.isalnum() else "_" for ch in str(col)) or "col"
            if tag[0].isdigit():
                tag = "c_" + tag
            ET.SubElement(rec, tag).text = str(row[col])
    c4.download_button(
        "XML", ET.tostring(root, encoding="utf-8", xml_declaration=True), f"{name}.xml",
        "application/xml", key=f"{key}_xml",
    )


def status(ok):
    return "✅ Sağlandı" if ok else "❌ Sağlanamadı"


def band(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    return fig


st.title("📊 RagBench: Chunk Stratejisi ve Vektör Veritabanı Paneli")

st.sidebar.header("Veri Seti")
dataset_label = st.sidebar.radio("Gösterilecek sonuçlar", list(DATASETS.keys()))
RESULTS_CSV = DATASETS[dataset_label]
is_new = dataset_label.startswith("Yeni")

if not RESULTS_CSV.exists():
    st.warning(f"`{RESULTS_CSV.name}` bulunamadı. Önce `python src\\export_results_csv.py` komutunu çalıştırın.")
    st.stop()

raw = pd.read_csv(RESULTS_CSV, encoding="utf-8-sig")
df_all = prepare_main(raw)

st.sidebar.header("Veritabanı")
db_options = [d for d in DB_ORDER if d in df_all["Veritabanı"].unique()]
selected_dbs = st.sidebar.multiselect("Gösterilecek veritabanları", db_options, default=db_options)
if not selected_dbs:
    st.warning("Sol menüden en az bir veritabanı seçin.")
    st.stop()
df = df_all[df_all["Veritabanı"].isin(selected_dbs)].copy()

with st.sidebar.expander("Ana tabloyu dışa aktar"):
    download_buttons(df.drop(columns=["Tasarım", "Ayar"]), "ragbench_results", "side")

if not is_new:
    st.caption("SmartestQA Excel veri seti (eski), 6 chunk ayarı, `BAAI/bge-m3` 1024-d vektörler")
    st.warning("Eski sonuçlar farklı veri seti ve farklı doğru-cevap yöntemiyle üretildi; yeni sonuçlarla doğrudan karşılaştırılamaz.")
    c1, c2, c3 = st.columns(3)
    c1.metric("En yüksek Recall@5", f"{df['R@5'].max():.3f}")
    c2.metric("En yüksek MRR", f"{df['MRR'].max():.3f}")
    c3.metric("En hızlı arama", f"{df['Ort. Arama (ms)'].min():.2f} ms")
    left, right = st.columns(2)
    left.plotly_chart(band(px.bar(df, x="Ayar", y="Ort. Arama (ms)", color="Veritabanı", barmode="group",
                                 color_discrete_map=DB_COLORS, title="Ortalama arama gecikmesi (ms)")), **STRETCH)
    right.plotly_chart(band(px.bar(df, x="Ayar", y="R@5", color="Veritabanı", barmode="group",
                                  color_discrete_map=DB_COLORS, title="Recall@5")), **STRETCH)
    st.dataframe(df.drop(columns=["Tasarım", "Ayar"]), **STRETCH, hide_index=True)
    st.stop()

st.caption("SmartestQA CSV veri seti: 436 kayıt, 80 soru, `BAAI/bge-m3` 1024-d vektörler, HNSW (M=16, ef_construction=100, ef_search=64), K=5")

rescore, rescore_name = latest_export("rescore_alt_gold_*.csv")
mfilter, mfilter_name = latest_export("module_filter_*.csv")
scale, scale_name = latest_export("scale_benchmark_*.csv")

tab_summary, tab_design, tab_db, tab_filter, tab_scale, tab_tables = st.tabs(
    ["🎯 Özet", "🧩 Tasarım karşılaştırması", "🗄️ Veritabanı karşılaştırması", "🔎 Modül filtresi", "📈 Ölçek testi", "📋 Tablolar"]
)

with tab_summary:
    st.subheader("Şirket hedefleri")
    by_design = {d: df[df["Tasarım"] == d] for d in DESIGN_ORDER}
    rows = []
    for d, part in by_design.items():
        if part.empty:
            continue
        ok = int((part["R@5"] >= TARGET_RECALL).sum())
        rows.append({
            "Ölçüt": f"Recall@5 ≥ {TARGET_RECALL:.2f} — {d}",
            "Ölçülen": f"{ok} / {len(part)} kombinasyon hedefi geçti (en iyi {part['R@5'].max():.3f})",
            "Durum": status(ok == len(part)) if ok == len(part) else ("❌ Sağlanamadı" if ok == 0 else "⚠️ Kısmen"),
        })
    worst_main = df["p95 Arama (ms)"].max()
    rows.append({"Ölçüt": f"p95 < {TARGET_P95_MS:.0f} ms — temel benchmark", "Ölçülen": f"en kötü {worst_main:.2f} ms", "Durum": status(worst_main < TARGET_P95_MS)})
    if mfilter is not None:
        worst_f = mfilter["p95_ms"].max()
        rows.append({"Ölçüt": f"p95 < {TARGET_P95_MS:.0f} ms — modül filtreli arama", "Ölçülen": f"en kötü {worst_f:.2f} ms", "Durum": status(worst_f < TARGET_P95_MS)})
    if scale is not None:
        worst_s = scale["p95_ms"].max()
        top = int(scale["chunks"].max())
        rows.append({"Ölçüt": f"p95 < {TARGET_P95_MS:.0f} ms — ölçek testi ({top:,} chunk)".replace(",", "."), "Ölçülen": f"en kötü {worst_s:.2f} ms", "Durum": status(worst_s < TARGET_P95_MS)})
    st.dataframe(pd.DataFrame(rows), **STRETCH, hide_index=True)
    st.caption("Bu sekmedeki Recall@5, ana tablodaki sıkı ölçüttür (yalnızca tek doğru kayıt sayılır). Şirketin onayladığı 'diğer kayıt' ölçütüyle birleştirilmiş tasarımın en iyisi 0,775, kısmi kayıtlarla 0,825'tir. Ayrıntı: Tasarım karşılaştırması sekmesi.")

    rec = by_design["Kayıt bazlı"]
    mer = by_design["Birleştirilmiş"]
    c1, c2, c3, c4 = st.columns(4)
    if not rec.empty:
        c1.metric("En iyi Recall@5 — kayıt bazlı", f"{rec['R@5'].max():.3f}")
    if not mer.empty:
        c2.metric("En iyi Recall@5 — birleştirilmiş", f"{mer['R@5'].max():.3f}")
    c3.metric("En hızlı arama", f"{df['Ort. Arama (ms)'].min():.2f} ms", df.loc[df['Ort. Arama (ms)'].idxmin(), "Veritabanı"])
    c4.metric("En kötü p95", f"{worst_main:.2f} ms")

    avg = df.groupby(["Tasarım", "Ayar"], observed=True, as_index=False)["R@5"].mean()
    fig = px.bar(avg, x="Ayar", y="R@5", color="Tasarım", barmode="group", color_discrete_map=DESIGN_COLORS,
                 category_orders={"Ayar": SETTING_ORDER, "Tasarım": DESIGN_ORDER}, text="R@5",
                 title="Recall@5: kayıtları birleştirmek ve kayıt bazlı tutmak (seçili veritabanlarının ortalaması)",
                 labels={"Ayar": "Chunk boyutu / overlap (token)"})
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig.add_hline(y=TARGET_RECALL, line_dash="dash", line_color="gray", annotation_text="hedef 0.80")
    fig.update_layout(yaxis_range=[0, 1.1])
    st.plotly_chart(band(fig, 420), **STRETCH)

with tab_design:
    metric = st.radio("Metrik", ["R@5", "P@5", "MRR"], horizontal=True)
    avg = df.groupby(["Tasarım", "Ayar"], observed=True, as_index=False)[metric].mean()
    fig = px.bar(avg, x="Ayar", y=metric, color="Tasarım", barmode="group", color_discrete_map=DESIGN_COLORS,
                 category_orders={"Ayar": SETTING_ORDER, "Tasarım": DESIGN_ORDER}, text=metric,
                 title=f"{metric}: tasarım ve chunk ayarına göre", labels={"Ayar": "Chunk boyutu / overlap (token)"})
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(yaxis_range=[0, 1.1])
    st.plotly_chart(band(fig, 420), **STRETCH)
    st.caption("Birleştirilmiş: aynı türdeki kayıtlar art arda eklenip sonra chunk'lara bölünür. Kayıt bazlı: her kayıt kendi başına bir doküman olur, yalnızca chunk boyutundan uzun kayıtlar bölünür.")

    if rescore is None:
        st.info("Onaylı ölçüt sonuçları yok. `python src\\rescore_alt_gold.py` komutunu çalıştırın.")
    else:
        rs = rescore.copy()
        rs["Tasarım"] = rs["config_id"].map(lambda c: "Birleştirilmiş" if c <= 6 else "Kayıt bazlı")
        rs["Ayar"] = rs["config_id"].map(lambda c: SETTING_ORDER[(c - 1) % 6])
        st.subheader("Doğru cevap ölçütünün etkisi")
        long = rs.melt(id_vars=["Tasarım", "Ayar"],
                       value_vars=["strict_recall", "approved_recall", "with_partial_recall"],
                       var_name="Ölçüt", value_name="Recall@5 (%)")
        long["Ölçüt"] = long["Ölçüt"].map({
            "strict_recall": "Sıkı (tek kayıt)",
            "approved_recall": "Onaylı (+ şirketin 'diğer kayıt'ları)",
            "with_partial_recall": "+ kısmi kayıtlar",
        })
        fig2 = px.bar(long, x="Ayar", y="Recall@5 (%)", color="Ölçüt", barmode="group", facet_col="Tasarım",
                      category_orders={"Ayar": SETTING_ORDER, "Tasarım": DESIGN_ORDER}, title="Recall@5 üç farklı doğruluk ölçütüyle",
                      labels={"Ayar": "Chunk boyutu / overlap (token)"})
        fig2.add_hline(y=TARGET_RECALL * 100, line_dash="dash", line_color="gray")
        fig2.update_layout(yaxis_range=[0, 105])
        st.plotly_chart(band(fig2, 420), **STRETCH)
        st.caption(f"Kaynak: {rescore_name}. Son 3 koşu × 3 veritabanı ortalaması. Şirket 80 sorunun 80'ini doğruladı; 34 soruda başka kayıtlar da cevabı içeriyor.")

        kinds = [c for c in ["approved_REQ", "approved_TC", "approved_DEF", "approved_DOC"] if c in rs.columns]
        if kinds:
            lk = rs.melt(id_vars=["Tasarım", "Ayar"], value_vars=kinds, var_name="Tür", value_name="Recall@5 (%)")
            lk["Tür"] = lk["Tür"].str.replace("approved_", "", regex=False)
            fig3 = px.bar(lk, x="Ayar", y="Recall@5 (%)", color="Tür", barmode="group", facet_col="Tasarım",
                          category_orders={"Ayar": SETTING_ORDER, "Tasarım": DESIGN_ORDER},
                          title="Kaynak türüne göre Recall@5 (onaylı ölçüt)", labels={"Ayar": "Chunk boyutu / overlap (token)"})
            fig3.update_layout(yaxis_range=[0, 105])
            st.plotly_chart(band(fig3, 420), **STRETCH)
            st.caption("REQ: gereksinim, TC: test case, DEF: hata kaydı, DOC: doküman.")

with tab_db:
    design = st.radio("Tasarım", DESIGN_ORDER[::-1], horizontal=True)
    part = df[df["Tasarım"] == design]
    if part.empty:
        st.info("Seçilen tasarım için veri yok.")
    else:
        c1, c2 = st.columns(2)
        f1 = px.bar(part, x="Ayar", y="Ort. Arama (ms)", color="Veritabanı", barmode="group", color_discrete_map=DB_COLORS,
                    category_orders={"Ayar": SETTING_ORDER}, title="Ortalama arama gecikmesi (ms)", labels={"Ayar": "Chunk / overlap"})
        c1.plotly_chart(band(f1), **STRETCH)
        f2 = px.bar(part, x="Ayar", y="p95 Arama (ms)", color="Veritabanı", barmode="group", color_discrete_map=DB_COLORS,
                    category_orders={"Ayar": SETTING_ORDER}, title="p95 arama gecikmesi (ms) — hedef < 300 ms", labels={"Ayar": "Chunk / overlap"})
        c2.plotly_chart(band(f2), **STRETCH)
        c3, c4 = st.columns(2)
        f3 = px.bar(part, x="Ayar", y="Yazma (sn)", color="Veritabanı", barmode="group", color_discrete_map=DB_COLORS,
                    category_orders={"Ayar": SETTING_ORDER}, title="Toplu yazma süresi (sn)", labels={"Ayar": "Chunk / overlap"})
        c3.plotly_chart(band(f3), **STRETCH)
        if "Depolama (MB)" in part.columns and pd.to_numeric(part["Depolama (MB)"], errors="coerce").notna().any():
            tmp = part.copy()
            tmp["Depolama (MB)"] = pd.to_numeric(tmp["Depolama (MB)"], errors="coerce")
            f4 = px.bar(tmp, x="Ayar", y="Depolama (MB)", color="Veritabanı", barmode="group", color_discrete_map=DB_COLORS,
                        category_orders={"Ayar": SETTING_ORDER}, title="Depolama (MB)", labels={"Ayar": "Chunk / overlap"})
            c4.plotly_chart(band(f4), **STRETCH)
        summary = part.groupby("Veritabanı", observed=True).agg(
            **{"Ort. arama (ms)": ("Ort. Arama (ms)", "mean"), "En kötü p95 (ms)": ("p95 Arama (ms)", "max"),
               "Ort. yazma (sn)": ("Yazma (sn)", "mean"), "Ort. R@5": ("R@5", "mean")}
        ).round(3).reset_index()
        st.subheader("Veritabanı özeti")
        st.dataframe(summary, **STRETCH, hide_index=True)

with tab_filter:
    if mfilter is None:
        st.info("Modül filtresi sonucu yok. `python src\\benchmark_module_filter.py` komutunu çalıştırın.")
    else:
        st.caption(f"Kaynak: {mfilter_name}. Şirket hedefi: vektör arama + proje filtresi dahil p95 < 300 ms. Proje tek olduğu için modül kodu (M01–M20, kodsuz kayıtlar YOK) filtre olarak kullanıldı.")
        g = mfilter[mfilter["scenario"] == "gold_module"].copy()
        sw = mfilter[mfilter["scenario"] == "sweep"].copy()
        g["Filtre"] = g["filter"].map({"yok": "Filtresiz", "var": "Modül filtreli"})
        left, right = st.columns(2)
        fr = px.bar(g, x="variant", y="recall_at_5", color="Filtre", barmode="group", text="recall_at_5",
                    category_orders={"variant": DB_ORDER}, title="Recall@5 (%) — filtresiz ve filtreli", labels={"variant": ""})
        fr.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fr.update_layout(yaxis_range=[90, 101])
        left.plotly_chart(band(fr), **STRETCH)
        fp = px.bar(g, x="variant", y="p95_ms", color="Filtre", barmode="group", text="p95_ms",
                    category_orders={"variant": DB_ORDER}, title="p95 gecikme (ms) — filtresiz ve filtreli", labels={"variant": ""})
        fp.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        right.plotly_chart(band(fp), **STRETCH)

        if not sw.empty:
            sw["Seçicilik (%)"] = pd.to_numeric(sw["selectivity_pct"], errors="coerce")
            fl = px.scatter(sw, x="Seçicilik (%)", y="p95_ms", color="variant", log_x=True,
                            color_discrete_map=DB_COLORS, category_orders={"variant": DB_ORDER},
                            hover_data=["module", "chunks", "short_results"],
                            title="Her modül filtresi için p95 gecikme (ms): nokta = bir modül",
                            labels={"p95_ms": "p95 (ms)", "variant": ""})
            fl.update_traces(marker=dict(size=9, opacity=0.8))
            fl.update_xaxes(tickvals=[0.2, 0.5, 1, 2, 5, 10, 20, 40], ticktext=["0.2", "0.5", "1", "2", "5", "10", "20", "40"])
            st.plotly_chart(band(fl, 420), **STRETCH)
            short = sw[sw["short_results"] > 0]
            if not short.empty:
                items = ", ".join(f"{r.variant} / {r.module}: {int(r.short_results)}" for r in short.itertuples())
                st.warning(f"Beklenenden az sonuç döndüren filtreler (varyant / modül: eksik sorgu sayısı): {items}")
            else:
                st.success("Hiçbir filtrede eksik sonuç yok.")
        st.dataframe(g.drop(columns=["Filtre"]).fillna("").astype(str), **STRETCH, hide_index=True)

with tab_scale:
    if scale is None:
        st.info("Ölçek testi sonucu yok. `python src\\benchmark_scale.py` komutunu çalıştırın.")
    else:
        st.caption(f"Kaynak: {scale_name}. Büyük ölçekler 463 gerçek chunk'ın gürültü eklenmiş kopyalarıdır (×10 ≈ 4.630, ×50 ≈ 23.150 chunk). Sonuçlar yalnızca gecikme, plan seçimi ve hata davranışı içindir; doğruluk için kullanılmaz.")
        sc = scale.copy()
        p95_col = st.radio(
            "Gecikme ölçüsü",
            [c for c in ["p95_ms", "p95_median_of_repeats_ms"] if c in sc.columns],
            format_func=lambda c: "p95 (tüm sorgular)" if c == "p95_ms" else "p95 (3 tekrarın medyanı)",
            horizontal=True,
        )
        options = ["En kötü senaryo"] + list(dict.fromkeys(sc["scenario"]))
        pick = st.selectbox("Senaryo", options)
        if pick == "En kötü senaryo":
            plot = sc.groupby(["variant", "chunks"], as_index=False)[p95_col].max()
        else:
            plot = sc[sc["scenario"] == pick].groupby(["variant", "chunks"], as_index=False)[p95_col].max()
        fl = px.line(plot.sort_values("chunks"), x="chunks", y=p95_col, color="variant", markers=True, log_x=True,
                     line_dash="variant", line_dash_map={"PGVector": "solid", "PGVector-iterative": "dash", "Qdrant": "solid", "ChromaDB": "solid"},
                     color_discrete_map=DB_COLORS, category_orders={"variant": DB_ORDER},
                     title=f"Chunk sayısına göre p95 gecikme (ms) — {pick}",
                     labels={"chunks": "Chunk sayısı", p95_col: "p95 (ms)", "variant": ""})
        fl.update_xaxes(tickvals=[463, 4630, 23150], ticktext=["463", "4.630", "23.150"])
        st.plotly_chart(band(fl, 420), **STRETCH)
        st.caption(f"Şirket hedefi: p95 < {TARGET_P95_MS:.0f} ms. Ölçülen en kötü değer: {sc[p95_col].max():.2f} ms.")

        pivot = sc.groupby(["variant", "chunks"])[p95_col].max().unstack("chunks").round(2).reset_index()
        pivot.columns = ["Varyant"] + [f"{int(c):,} chunk".replace(",", ".") for c in pivot.columns[1:]]
        st.subheader("En kötü senaryo p95 (ms)")
        st.dataframe(pivot, **STRETCH, hide_index=True)

        issues = sc.groupby(["variant", "chunks"], as_index=False).agg(eksik=("short_results", "sum"), hata=("errors", "sum") if "errors" in sc.columns else ("short_results", "sum"))
        issues = issues[(issues["eksik"] > 0) | (issues["hata"] > 0)]
        if not issues.empty:
            st.warning("Eksik sonuç veya hata görülen kombinasyonlar:")
            st.dataframe(issues.rename(columns={"variant": "Varyant", "chunks": "Chunk", "eksik": "Eksik sonuç", "hata": "İstisna (hata)"}),
                         **STRETCH, hide_index=True)
        else:
            st.success("Hiçbir ölçekte eksik sonuç veya hata yok.")

with tab_tables:
    st.subheader("Temel benchmark sonuçları")
    show = df.drop(columns=["Ayar"]).rename(columns={"Tasarım": "Tasarım (rec_ = kayıt bazlı)"})
    st.dataframe(show, **STRETCH, hide_index=True)
    download_buttons(df.drop(columns=["Tasarım", "Ayar"]), "benchmark_results", "t_main")
    for title, frame, name, key in [
        ("Onaylı ölçüt (rescore)", rescore, "rescore_alt_gold", "t_resc"),
        ("Modül filtresi", mfilter, "module_filter", "t_filt"),
        ("Ölçek testi", scale, "scale_benchmark", "t_scale"),
    ]:
        with st.expander(title):
            if frame is None:
                st.info("Bu sonuç dosyası bulunamadı.")
            else:
                st.dataframe(frame.fillna("").astype(str), **STRETCH, hide_index=True)
                download_buttons(frame, name, key)
