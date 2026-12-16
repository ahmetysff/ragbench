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
```

---

## ⚙️ Veri Hazırlama ve Parçalama Mantığı

PostgreSQL `source_document` tablosundaki **830 satırlık** SmartestQA kaydı, başlıklarındaki `" - Satır"` eki temizlenerek Excel sayfası bazında gruplanmış ve **13 anlamlı, uzun döküman** haline getirilmiştir. Böylece veri kaybı olmadan `200`, `500` ve `1000` token ayarlarının gerçekten farklı sayıda parça üretmesi sağlanmıştır:

| Konfigürasyon | Chunk Size (Token) | Overlap | Üretilen Parça Sayısı |
| :--- | :---: | :---: | :---: |
| `chunks_200_nov` | 200 | 0 | 335 |
| `chunks_200_ov` | 200 | 20 (%10) | 335 |
| `chunks_500_nov` | 500 | 0 | 133 |
| `chunks_500_ov` | 500 | 50 (%10) | 134 |
| `chunks_1000_nov` | 1000 | 0 | 70 |
| `chunks_1000_ov` | 1000 | 100 (%10) | 76 |

---

## 📈 Özet Benchmark Sonuçları

| Chunk Ayarı | P@5 | R@5 | MRR | En Hızlı Yazma | En Hızlı Arama |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **200t (overlap=0)** | **0.64** | **0.70** | **0.80** | Qdrant (0.0706 sn) | ChromaDB (3.05 ms) |
| **200t (overlap=20)** | **0.64** | **0.70** | **0.80** | Qdrant (0.1183 sn) | ChromaDB (4.07 ms) |
| **500t (overlap=0)** | 0.52 | **0.70** | 0.70 | Qdrant (0.0719 sn) | ChromaDB (2.11 ms) |
| **500t (overlap=50)** | 0.52 | **0.70** | 0.70 | Qdrant (0.0695 sn) | ChromaDB (2.33 ms) |
| **1000t (overlap=0)** | 0.48 | 0.60 | 0.64–0.65 | Qdrant (0.0345 sn) | ChromaDB (2.13 ms) |
| **1000t (overlap=100)** | 0.48 | 0.60 | 0.64 | Qdrant (0.0508 sn) | ChromaDB (2.23 ms) |

### Temel Bulgular
* **Doğruluk:** En yüksek arama doğruluğu **`chunk_size=200`** ayarında (`P@5: 0.64`, `R@5: 0.70`, `MRR: 0.80`) elde edilmiştir. Parça boyutu büyüdükçe (500 ve 1000 token) anlamsal odak dağıldığı için doğruluk skorları düşmüştür.
* **Yazma Hızı:** Toplu yazmada (`upsert`) **Qdrant** (`0.0345–0.1183 sn`) tüm ayarlarda açık ara liderdir.
* **Arama Gecikmesi:** Ortalama sorgu gecikmesinde **ChromaDB** (`2.11–4.07 ms`) en düşük süreyi vermiştir.
* **Tutarlılık:** Üç veritabanı da neredeyse tüm konfigürasyonlarda birebir aynı doğruluk skorlarını üretmiştir.

---

## 🚀 Kurulum ve Çalıştırma

1. **Docker servislerini başlatın** (PostgreSQL/PGVector, Qdrant, ChromaDB):
   ```powershell
   docker compose up -d
   ```

2. **Sanal ortamı aktif edin ve bağımlılıkları yükleyin:**
   ```powershell
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Benchmark testini çalıştırın** (sonuçları `benchmark_results.csv` dosyasına yazar):
   ```powershell
   python src/runner.py
   ```

4. **Etkileşimli dashboard'u açın:**
   ```powershell
   streamlit run src/dashboard.py
   ```

---

## 🖥️ Dashboard Özellikleri

* **Chunk Ayarı Filtresi:** 200 / 500 / 1000 token ve overlap kombinasyonlarını okunabilir Türkçe etiketlerle seçme ve karşılaştırma.
* **Veritabanı Filtresi:** Grafik renkleriyle eşleşen sabit renkli (`PGVector`, `Qdrant`, `ChromaDB`) etiketlerle tek tıkla ekleme/kaldırma.
* **Canlı Metrikler & Grafikler:** En hızlı arama/yazma kartları, toplu yazma süresi, ortalama arama gecikmesi, P@5 / R@5 / MRR doğruluk grafikleri ve ham sonuç tablosu.
