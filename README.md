# 📊 RagBench: Vektör Veritabanı & Chunk Stratejisi Benchmark Paneli

**RagBench**, SmartestQA veri setine ait yapısal veritabanı kayıtları üzerinde **PGVector**, **Qdrant** ve **ChromaDB** vektör veritabanlarını; 6 farklı parçalama (chunking) stratejisi ve **`BAAI/bge-m3`** (1024 boyutlu) embedding modeliyle karşılaştıran uçtan uca bir RAG (Retrieval) benchmark projesidir.

---

## 🎯 Proje Amacı

Farklı chunk boyutlarının ve örtüşme (overlap) oranlarının;
* **Toplu yazma süresine (sn)**
* **Ortalama arama gecikmesine (ms)**
* **Arama doğruluğuna (Precision@5, Recall@5, MRR)**

olan etkisini kontrollü ve tekrarlanabilir bir ortamda ölçüp etkileşimli bir Streamlit dashboard'u üzerinden görselleştirmek.

---

## 🧱 Mimari ve Teknoloji Yığını

* **Altyapı:** Docker & Docker Compose
* **Vektör Veritabanları:** PostgreSQL (`pgvector`), Qdrant, ChromaDB
* **Embedding Modeli:** `BAAI/bge-m3` (1024-d yoğun vektörler)
* **Programlama Dili:** Python 3
* **Görselleştirme:** Streamlit & Plotly

---

## 📂 Proje Yapısı

```text
ragbench/
├── src/
│   ├── etl.py             # Veriyi PostgreSQL source_document tablosuna yükler
│   ├── chunker.py         # 6 farklı chunk stratejisi (200/500/1000 token, overlap var/yok)
│   ├── embedder.py        # BAAI/bge-m3 ile toplu ve sorgu bazlı vektör üretimi
│   ├── vector_dbs.py      # PGVector, Qdrant ve ChromaDB yazma/arama arayüzleri
│   ├── metrics.py         # Precision@5, Recall@5 ve MRR hesaplamaları
│   ├── runner.py          # Sayfa bazlı gruplama ile tam ölçekli benchmark çalıştırıcı
│   └── dashboard.py       # Canlı, filtrelenebilir Streamlit & Plotly paneli
├── benchmark_results.csv  # Benchmark deney sonuçları
├── requirements.txt       # Python bağımlılıkları
└── README.md
