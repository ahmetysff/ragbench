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
    "Son veri seti · CSV (436 kayıt, 80 soru)": ROOT / "benchmark_results.csv",
    "İlk veri seti · Demo (830 kayıt, 5 soru)": ROOT / "benchmark_results_excel_v2.csv",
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
    if key == "side":
        c1, c2 = st.columns(2)
        c3, c4 = st.columns(2)
    else:
        c1, c2, c3, c4 = st.columns(4)
    c1.download_button("CSV", df.to_csv(index=False).encode("utf-8-sig"), f"{name}.csv", "text/csv", key=f"{key}_csv", **STRETCH)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Results")
    c2.download_button(
        "XLSX", buf.getvalue(), f"{name}.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"{key}_xlsx", **STRETCH,
    )
    c3.download_button(
        "JSON", df.to_json(orient="records", force_ascii=False, indent=2).encode("utf-8"),
        f"{name}.json", "application/json", key=f"{key}_json", **STRETCH,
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
        "application/xml", key=f"{key}_xml", **STRETCH,
    )


def status(ok):
    return "✅ Sağlandı" if ok else "❌ Sağlanamadı"


def band(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    return fig


st.markdown("""
<style>
.block-container {
    padding-top: 2.4rem;
    padding-bottom: 3rem;
}
[data-testid="stSidebar"] {
    border-right: 1px solid rgba(128,145,172,.18);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 10px 9px;
    margin-bottom: 4px;
    border-radius: 10px;
    border: 1px solid rgba(128,145,172,.18);
    transition: background .2s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: rgba(80,140,250,.12);
    border-color: rgba(80,140,250,.65);
}
[data-testid="stDownloadButton"] button {
    width: 100%;
    min-height: 42px;
    border-radius: 9px;
    font-weight: 600;
}
[data-testid="stDownloadButton"] button p {
    white-space: nowrap;
    font-size: 13px;
}
[data-testid="stDownloadButton"] button:hover {
    border-color: #5794ef;
    background: rgba(87,148,239,.10);
}
[data-testid="stMetric"] {
    border: 1px solid rgba(130,145,170,.22);
    border-radius: 14px;
    padding: 15px 18px;
    background: rgba(128,145,172,.055);
    min-height: 118px;
}
[data-testid="stMetricValue"] {
    font-weight: 650;
}
[data-testid="stTabs"] button {
    font-weight: 600;
}
.rb-eyebrow {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: #719df9;
    margin-bottom: 5px;
}
.rb-title {
    font-size: clamp(27px, 3vw, 42px);
    font-weight: 750;
    line-height: 1.15;
    letter-spacing: -1px;
    margin-bottom: 10px;
}
.rb-note {
    border: 1px solid rgba(128,145,172,.20);
    border-radius: 12px;
    padding: 14px 18px;
    font-size: 14px;
    line-height: 1.65;
    margin: 5px 0 15px;
    background: rgba(128,145,172,.05);
}
.rb-note strong {
    font-weight: 650;
}
.rb-card {
    border: 1px solid rgba(128,145,172,.22);
    border-radius: 14px;
    padding: 17px;
    min-height: 168px;
    background: rgba(128,145,172,.055);
    margin-bottom: 8px;
}
.rb-card-label {
    font-size: 13px;
    font-weight: 600;
    opacity: .85;
}
.rb-card-value {
    font-size: clamp(24px, 2.15vw, 36px);
    font-weight: 700;
    line-height: 1.4;
    margin: 8px 0;
    letter-spacing: -.6px;
}
.rb-card-detail {
    font-size: 13px;
    line-height: 1.4;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="rb-eyebrow">RAGBENCH · PERFORMANS ANALİZİ</div>'
    '<div class="rb-title">Vektör Veritabanı Karşılaştırması</div>',
    unsafe_allow_html=True
)

def rb_note(body):
    st.markdown(
        '<div class="rb-note">' + body + '</div>',
        unsafe_allow_html=True
    )

def rb_design_info():
    a, b = st.columns(2)
    with a:
        rb_note(
            '<strong>Birleştirilmiş</strong><br>'
            'Aynı türdeki kayıtlar birlikte bölünür. '
            'Bir metin parçasında farklı kayıtların bilgileri bulunabilir.'
        )
    with b:
        rb_note(
            '<strong>Kayıt bazlı</strong><br>'
            'Her kayıt ayrı tutulur. Yalnızca uzun kayıtlar bölünür. '
            'Farklı kayıtların bilgileri aynı parçaya girmez.'
        )

RB_METRICS = {
    "R@5": (
        "<strong>Recall@5 · Doğru cevapları bulma oranı</strong><br>"
        "Bulunması gereken doğru cevapların ne kadarı "
        "ilk 5 sonuçta yer alıyor? Yüksek olması daha iyidir."
    ),
    "P@5": (
        "<strong>Precision@5 · Sonuçların doğruluğu</strong><br>"
        "Getirilen ilk 5 sonucun ne kadarı doğru? "
        "Örneğin 5 sonuçtan 3 tanesi doğruysa Precision %60 olur."
    ),
    "MRR": (
        "<strong>MRR · İlk doğru cevabın sıralaması</strong><br>"
        "İlk doğru cevap ne kadar yukarıdaysa puan o kadar yüksektir. "
        "İlk sırada 1, ikinci sırada 0,5 puan alınır. "
        "MRR tüm soruların ortalamasıdır."
    ),
}

def rb_leaders(frame):
    from html import escape

    cards = [
        ("En yüksek Recall@5", "R@5", True, "#32C995"),
        ("En hızlı arama", "Ort. Arama (ms)", False, "#7299FF"),
        ("En hızlı yazma", "Yazma (sn)", False, "#F5B65A"),
        ("En yüksek MRR", "MRR", True, "#B795FF"),
    ]

    cols = st.columns(4)

    for col, (label, field, high, accent) in zip(cols, cards):
        values = pd.to_numeric(frame[field], errors="coerce")
        best = values.max() if high else values.min()

        if pd.isna(best):
            continue

        winners = frame.loc[values.eq(best)]
        dbs = list(dict.fromkeys(winners["Veritabanı"].astype(str)))
        designs = list(dict.fromkeys(
            str(x) for x in winners["Tasarım"].dropna()
        ))

        db_label = (
            "Tüm veritabanları"
            if len(dbs) == 3
            else " · ".join(dbs)
        )

        design_label = " · ".join(designs)
        settings = list(dict.fromkeys(
            str(x) for x in winners["Ayar"].dropna()
        ))

        setting_label = (
            settings[0] + " token"
            if len(settings) == 1
            else str(len(settings)) + " farklı ayar"
        )

        if field == "R@5":
            value = f"%{best * 100:.2f}"
        elif field == "MRR":
            value = f"{best:.4f}"
        elif field == "Yazma (sn)":
            value = f"{best:.3f} sn"
        else:
            value = f"{best:.2f} ms"

        value = value.replace(".", ",")

        detail = (
            escape(db_label) + "<br>"
            + escape(design_label + " · " + setting_label)
        )

        with col:
            st.markdown(
                f'<div class="rb-card" style="border-top:3px solid {accent}">'
                f'<div class="rb-card-label">{label}</div>'
                f'<div class="rb-card-value">{value}</div>'
                f'<div class="rb-card-detail">{detail}</div>'
                '</div>',
                unsafe_allow_html=True
            )


st.sidebar.subheader("Veri seti")
dataset_label = st.sidebar.radio("Gösterilecek sonuçlar", list(DATASETS.keys()), label_visibility="collapsed")
RESULTS_CSV = DATASETS[dataset_label]
is_new = RESULTS_CSV.name == "benchmark_results.csv"

if not RESULTS_CSV.exists():
    st.warning(f"`{RESULTS_CSV.name}` bulunamadı. Önce `python src\\export_results_csv.py` komutunu çalıştırın.")
    st.stop()

raw = pd.read_csv(RESULTS_CSV, encoding="utf-8-sig")
df_all = prepare_main(raw)

st.sidebar.divider()
st.sidebar.subheader("Veritabanları")
st.sidebar.caption("Karşılaştırmak istediklerini seç.")

db_options = [
    d for d in DB_ORDER
    if d in df_all["Veritabanı"].unique()
]

selected_dbs = []

for db in db_options:
    color = DB_COLORS[db]
    slug = db.lower().replace("-", "_")
    box_key = "rb_db_" + slug
    check_key = "rb_check_" + slug

    with st.sidebar.container(key=box_key):
        enabled = st.checkbox(
            db,
            value=True,
            key=check_key
        )

    if enabled:
        selected_dbs.append(db)

    background = color + "20" if enabled else "rgba(128,145,172,.035)"
    border = color if enabled else "rgba(128,145,172,.18)"
    opacity = "1" if enabled else ".48"
    marker = color if enabled else "#87909d"

    st.sidebar.markdown(
        f"""
        <style>
        .st-key-{box_key} {{
            border: 1px solid {border};
            border-left: 5px solid {marker};
            background: {background};
            border-radius: 11px;
            padding: 9px 13px;
            opacity: {opacity};
            transition: all .2s ease;
        }}
        .st-key-{box_key} label {{
            width: 100%;
            cursor: pointer;
        }}
        .st-key-{box_key} label p {{
            font-size: 15px;
            font-weight: 650;
        }}
        .st-key-{box_key} label:has(input:checked) > span:first-child {{
            background-color: {color} !important;
            border-color: {color} !important;
        }}
        .st-key-{box_key}:hover {{
            opacity: 1;
            border-color: {color};
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

st.sidebar.caption(
    f"{len(selected_dbs)} / {len(db_options)} veritabanı seçili"
)
st.sidebar.divider()


if not selected_dbs:
    st.warning("Sol menüden en az bir veritabanı seçin.")
    st.stop()
df = df_all[df_all["Veritabanı"].isin(selected_dbs)].copy()

with st.sidebar.expander("Sonuçları dışa aktar", expanded=True):
    st.caption("Seçili veritabanlarının sonuçlarını indir.")
    download_buttons(df.drop(columns=["Tasarım", "Ayar"]), "ragbench_results", "side")

if not is_new:
    st.caption("SmartestQA Excel V2 (830 kayıt, 13 doküman, 5 soru, 6 chunk ayarı, 3 tekrar, `BAAI/bge-m3` 1024-d vektörler)")
    st.info(
        "Bu ilk demo çalışmasında 830 Excel satırı 13 sayfada "
        "gruplandırıldı. Soru seti ve değerlendirme yöntemi farklı "
        "olduğu için son CSV sonuçlarıyla doğrudan karşılaştırılamaz."
    )
    rb_note(
        "<strong>Recall@5</strong> · Doğru dokümanların ilk beş sonuçta bulunma oranı.<br>"
        "<strong>MRR</strong> · İlk doğru sonucun sıralama başarısı.<br>"
        "<strong>Arama süresi</strong> · Veritabanının sonuç getirme süresi."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("En yüksek Recall@5", f"{df['R@5'].max():.3f}")
    c2.metric("En yüksek MRR", f"{df['MRR'].max():.3f}")
    c3.metric("En hızlı arama", f"{df['Ort. Arama (ms)'].min():.2f} ms")
    for field, title in [
        (
            "Ort. Arama (ms)",
            "Ortalama arama gecikmesi (ms)"
        ),
        (
            "R@5",
            "Recall@5"
        )
    ]:

        st.subheader(title)

        chart = px.bar(
            df,
            x="Ayar",
            y=field,
            color="Veritabanı",
            barmode="group",
            color_discrete_map=DB_COLORS,
            category_orders={
                "Ayar": SETTING_ORDER
            },
            labels={
                "Ayar": "Token / ortak token",
                "Veritabanı": ""
            }
        )

        chart.update_layout(
            legend=dict(
                orientation="h",
                x=0,
                y=1.03,
                yanchor="bottom"
            ),
            bargap=0.24,
            bargroupgap=0.06
        )

        chart.update_xaxes(
            automargin=True
        )

        chart.update_yaxes(
            automargin=True
        )

        if field == "R@5":

            chart.update_yaxes(
                range=[0, 1],
                tickformat=".0%",
                title="Recall@5"
            )

        st.plotly_chart(
            band(chart, 340),
            **STRETCH
        )
    st.dataframe(df.drop(columns=["Tasarım", "Ayar"]), **STRETCH, hide_index=True)
    st.stop()

st.caption("SmartestQA CSV veri seti: 436 kayıt, 80 soru, `BAAI/bge-m3` 1024-d vektörler, HNSW (M=16, ef_construction=100, ef_search=64), K=5")

rescore, rescore_name = latest_export("rescore_alt_gold_*.csv")
mfilter, mfilter_name = latest_export("module_filter_*.csv")
scale, scale_name = latest_export("scale_benchmark_*.csv")

active_variants = list(selected_dbs)

if "PGVector" in selected_dbs:
    active_variants.append("PGVector-iterative")

if mfilter is not None:
    mfilter = mfilter[
        mfilter["variant"].isin(active_variants)
    ].copy()
    if mfilter.empty:
        mfilter = None

if scale is not None:
    scale = scale[
        scale["variant"].isin(active_variants)
    ].copy()
    if scale.empty:
        scale = None

tab_summary, tab_design, tab_db, tab_filter, tab_scale, tab_tables = st.tabs(
    ["🎯 Özet", "🧩 Tasarım karşılaştırması", "🗄️ Veritabanı karşılaştırması", "🔎 Modül filtresi", "📈 Ölçek testi", "📋 Tablolar"]
)

with tab_summary:
    st.subheader("Performans liderleri")
    st.caption(
        "Seçili veritabanları ve tüm chunk ayarları arasındaki "
        "en iyi sonuçlar. Eşit sonuçlar birlikte gösterilir."
    )
    rb_leaders(df)
    st.subheader("Hedeflere ne kadar ulaştık?")
    st.caption(
        "Doğru cevabı bulma oranı ve arama gecikmesi "
        "belirlenen proje hedefleriyle karşılaştırılır."
    )
    by_design = {d: df[df["Tasarım"] == d] for d in DESIGN_ORDER}
    rows = []
    for d, part in by_design.items():
        if part.empty:
            continue
        ok = int((part["R@5"] >= TARGET_RECALL).sum())
        rows.append({
            "Ölçüt": f"Recall@5 ≥ {TARGET_RECALL:.2f} — {d}",
            "Ölçülen": f"{ok} / {len(part)} kombinasyon hedefi sağladı",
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
    rb_note(
        "<strong>Recall@5</strong> · İlk 5 sonuç içinde doğru cevapları bulma oranı. "
        "<strong>Hedef %80 veya üzeri.</strong><br>"
        "<strong>p95</strong> · Aramaların %95’inin tamamlandığı süre sınırı. "
        "<strong>Hedef 300 ms altında.</strong>"
    )

    st.subheader("Kayıtları nasıl parçalamalıyız?")
    st.caption(
        "Aynı veri setinde iki farklı parçalama yönteminin "
        "doğru cevap bulma başarısını karşılaştırıyoruz."
    )


    avg = df.groupby(["Tasarım", "Ayar"], observed=True, as_index=False)["R@5"].mean()
    fig = px.bar(avg, x="Ayar", y="R@5", color="Tasarım", barmode="group", color_discrete_map=DESIGN_COLORS,
                 category_orders={"Ayar": SETTING_ORDER, "Tasarım": DESIGN_ORDER}, text="R@5",
                 title="Recall@5: kayıtları birleştirmek ve kayıt bazlı tutmak (seçili veritabanlarının ortalaması)",
                 labels={"Ayar": "Chunk boyutu / overlap (token)"})
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.add_hline(y=TARGET_RECALL, line_dash="dash", line_color="gray", annotation_text="hedef 0.80")
    fig.update_layout(yaxis_range=[0, 1.1])
    st.plotly_chart(band(fig, 420), **STRETCH)

    rb_design_info()
    st.caption(
        "Chunk, arama için oluşturulan metin parçasıdır. "
        "200 / 20, en fazla 200 token uzunluğunda ve "
        "20 token ortak içeriğe sahip parçaları ifade eder."
    )

with tab_design:
    st.subheader("Hangi tasarım daha doğru sonuç getiriyor?")
    metric = st.radio(
        "Karşılaştırılacak metrik",
        ["R@5", "P@5", "MRR"],
        horizontal=True
    )
    rb_note(RB_METRICS[metric])
    avg = df.groupby(["Tasarım", "Ayar"], observed=True, as_index=False)[metric].mean()
    fig = px.bar(avg, x="Ayar", y=metric, color="Tasarım", barmode="group", color_discrete_map=DESIGN_COLORS,
                 category_orders={"Ayar": SETTING_ORDER, "Tasarım": DESIGN_ORDER}, text=metric,
                 title=f"{metric}: tasarım ve chunk ayarına göre", labels={"Ayar": "Chunk boyutu / overlap (token)"})
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(yaxis_range=[0, 1.1])
    st.plotly_chart(band(fig, 420), **STRETCH)
    rb_design_info()

    if metric == "R@5":
        if rescore is None:
            st.info("Onaylı ölçüt sonuçları yok. `python src\\rescore_alt_gold.py` komutunu çalıştırın.")
        else:
            rs = rescore.copy()
            rs["Tasarım"] = rs["config_id"].map(lambda c: "Birleştirilmiş" if c <= 6 else "Kayıt bazlı")
            rs["Ayar"] = rs["config_id"].map(lambda c: SETTING_ORDER[(c - 1) % 6])
            st.subheader("Doğru cevabı nasıl değerlendiriyoruz?")
            rb_note(
                "<strong>Sıkı</strong> · Yalnızca önceden belirlenen doğru eşleşme kabul edilir.<br>"
                "<strong>Onaylı</strong> · Şirketin onayladığı diğer doğru kayıtlar da kabul edilir.<br>"
                "<strong>Kısmi</strong> · Cevabın bir bölümünü içeren kayıtlar da değerlendirilir."
            )
            st.caption(
                "Bu ek deney üç veritabanının ortak ortalamasını gösterir. "
                "Sol menüdeki filtre bu grafikleri değiştirmez."
            )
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
    st.subheader("Veritabanlarının performansı")
    rb_note(
        "<strong>Arama gecikmesi</strong> · Bir sorgunun sonuç getirme süresi.<br>"
        "<strong>p95</strong> · Aramaların %95’inin tamamlandığı süre sınırı.<br>"
        "<strong>Toplu yazma</strong> · Vektörlerin veritabanına aktarılma süresi.<br>"
        "<strong>Depolama</strong> · Ölçülen disk alanı. "
        "Süre ve alan değerlerinde düşük sonuçlar tercih edilir."
    )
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
        st.caption(
            "Seçilen tasarımın altı chunk ayarı üzerinden ortalama "
            "arama süresi, en yüksek p95, ortalama yazma süresi ve "
            "doğru cevap bulma oranı karşılaştırılır."
        )
        st.dataframe(summary, **STRETCH, hide_index=True)

with tab_filter:
    st.subheader("Aramayı belirli bir modülle sınırlamak")
    rb_note(
        "Örneğin yalnızca M06 modülündeki kayıtlar arasında arama "
        "yapıldığında hız ve doğruluk nasıl değişiyor?<br>"
        "<strong>Seçicilik</strong> · Filtre sonrasında aramaya uygun "
        "kalan kayıtların toplam içindeki oranıdır."
    )
    if mfilter is None:
        st.info("Modül filtresi sonucu yok. `python src\\benchmark_module_filter.py` komutunu çalıştırın.")
    else:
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

        st.caption(f"Kaynak: {mfilter_name}. Şirket hedefi: vektör arama + proje filtresi dahil p95 < 300 ms. Proje tek olduğu için modül kodu (M01–M20, kodsuz kayıtlar YOK) filtre olarak kullanıldı.")
        st.caption(
            "PGVector-iterative, filtreli aramalarda yeterli sonuç "
            "bulmak için ek tarama yapabilen PGVector seçeneğidir."
        )
with tab_scale:
    st.subheader("Veri büyüdükçe arama süresi nasıl değişiyor?")
    rb_note(
        "463 gerçek metin parçası temel alınarak 10 ve 50 kat "
        "büyüklükte sentetik veri oluşturuldu. "
        "Bu deney sistemin artan yük altındaki hızını "
        "ve hata davranışını gösterir."
    )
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
        sc["grup"] = (
            sc["scenario"]
            .str.replace(
                r"\s*\(\d+ chunk\)$",
                "",
                regex=True
            )
            .replace({
                "filtresiz": "Filtresiz",
                "kendi modulu": "Kendi modülü",
                "modul YOK": "Modül kodu yok"
            })
            .str.replace(
                "modul ",
                "Modül ",
                regex=False
            )
        )

        worst = "En kötü senaryo"

        pick = st.selectbox(
            "Senaryo",
            [worst] + list(sc["grup"].unique())
        )

        sc = (
            sc if pick == worst
            else sc[sc["grup"] == pick].copy()
        )

        plot = (
            sc.groupby(
                ["variant", "chunks"],
                as_index=False
            )[p95_col]
            .max()
            .sort_values("chunks")
        )

        plot["Boyut"] = plot["chunks"].map(
            lambda n: f"{n:,}".replace(",", ".")
        )

        st.subheader(f"{pick} · p95 gecikmesi")

        st.caption(
            "Her grup bir veri büyüklüğünü gösterir. "
            "Kısa sütun daha hızlı arama demektir."
        )

        fl = px.bar(
            plot,
            x="Boyut",
            y=p95_col,
            color="variant",
            barmode="group",
            text=p95_col,
            color_discrete_map=DB_COLORS,
            category_orders={
                "variant": DB_ORDER
            },
            labels={
                "Boyut": "Toplam parça sayısı",
                p95_col: "p95 (ms)",
                "variant": ""
            }
        )

        fl.update_traces(
            texttemplate="%{y:.2f}",
            textposition="outside",
            cliponaxis=False,
            textfont_size=13
        )

        fl.update_xaxes(
            type="category",
            automargin=True
        )

        fl.update_yaxes(
            range=[
                0,
                max(.1, plot[p95_col].max() * 1.22)
            ],
            automargin=True
        )

        fl.update_layout(
            legend=dict(
                orientation="h",
                y=1.04,
                yanchor="bottom",
                x=0
            ),
            bargap=0.25,
            bargroupgap=0.08
        )

        st.plotly_chart(
            band(fl, 430),
            **STRETCH
        )
        st.caption(f"Şirket hedefi: p95 < {TARGET_P95_MS:.0f} ms. Ölçülen en kötü değer: {sc[p95_col].max():.2f} ms.")

        pivot = sc.groupby(["variant", "chunks"])[p95_col].max().unstack("chunks").round(2).reset_index()
        pivot.columns = ["Varyant"] + [f"{int(c):,} chunk".replace(",", ".") for c in pivot.columns[1:]]
        st.subheader(f"{pick} · Tablo (ms)")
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
    st.subheader("Tüm deney sonuçları")
    st.caption(
        "Her satır bir veritabanı ve chunk ayarının "
        "üç tekrardan elde edilen özet sonucudur."
    )
    with st.expander("Tablodaki metrikler ne anlama geliyor?"):
        for explanation in RB_METRICS.values():
            rb_note(explanation)
        rb_note(
            "<strong>Chunk Size</strong> · Bir parçanın maksimum token sayısı.<br>"
            "<strong>Overlap</strong> · Komşu parçaların ortak token sayısı.<br>"
            "<strong>Chunk Count</strong> · Üretilen toplam parça sayısı.<br>"
            "<strong>Embed</strong> · Metinlerin vektöre dönüştürülme süresi.<br>"
            "<strong>p95</strong> · Sorguların %95’inin tamamlandığı süre sınırı."
        )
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
