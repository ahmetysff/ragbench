# RagBench — Vektör Veritabanı ve Chunk Stratejisi Karşılaştırması

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-336791)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)
![Model](https://img.shields.io/badge/Embedding-BGE--M3-orange)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

**VTYS Projesi | Grup B-6 | SmartestQA**

RagBench, farklı vektör veritabanlarının ve metin parçalama stratejilerinin bilgi getirme performansını karşılaştırmak amacıyla geliştirilen bir benchmark sistemidir.

Proje kapsamında PGVector, Qdrant ve ChromaDB aynı veri seti, embedding modeli, soru seti ve parçalama konfigürasyonları kullanılarak değerlendirilmektedir.

---

## 1. Projenin amacı

Proje aşağıdaki araştırma sorularını incelemektedir.

- Chunk boyutu arama başarısını nasıl etkiler?
- Overlap kullanımı doğru sonuçlara ulaşmayı nasıl etkiler?
- Hangi vektör veritabanı daha düşük arama gecikmesi sunar?
- Veritabanlarının yazma süreleri ve depolama ihtiyaçları nasıl değişir?
- Güncelliğini kaybetmiş indeksler arama sonuçlarını nasıl etkiler?
- İçerik değişikliklerinde gereksiz embedding üretimi nasıl önlenebilir?

### Performans hedefleri

| Metrik | Hedef |
|---|---:|
| Recall@5 | ≥ %80 |
| p95 arama gecikmesi | < 300 ms |

---

## 2. Sistem mimarisi

~~~mermaid
flowchart TD
    A[Excel ve CSV kaynakları] --> B[ETL ve veri temizleme]
    B --> C[PostgreSQL source_document]
    C --> D[Kaynak gruplandırma]
    D --> E[6 chunk konfigürasyonu]
    E --> F[BAAI/bge-m3 embedding]

    F --> G[PGVector]
    F --> H[Qdrant]
    F --> I[ChromaDB]

    J[Ground Truth soru seti] --> K[Benchmark]
    G --> K
    H --> K
    I --> K

    K --> L[PostgreSQL experiment ve result]
    L --> M[Metrik hesaplama]
    M --> N[CSV çıktıları ve raporlama]

    C --> O[Trigger ve sürüm yönetimi]
    O --> P[Artımlı senkronizasyon]
    P --> E
~~~

---

## 3. Kullanılan teknolojiler

| Teknoloji | Kullanım amacı |
|---|---|
| Python 3.11 | Uygulama ve deney yönetimi |
| PostgreSQL 16 | Ana ilişkisel veritabanı |
| PGVector | PostgreSQL üzerinde vektör arama |
| Qdrant | Vektör veritabanı |
| ChromaDB | Yerel kalıcı vektör veritabanı |
| Docker Compose | PostgreSQL ve Qdrant servisleri |
| BAAI/bge-m3 | 1024 boyutlu embedding üretimi |
| PyTorch | Model çalıştırma |
| Scikit-learn | Metrik doğrulaması |
| Psycopg | PostgreSQL bağlantısı |
| Streamlit ve Plotly | Görselleştirme |
| python-dotenv | Ortam değişkenleri |

### HNSW yapılandırması

| Parametre | Değer |
|---|---:|
| Vektör boyutu | 1024 |
| Benzerlik ölçütü | Cosine |
| M | 16 |
| ef_construction | 100 |
| ef_search | 64 |
| Top-K | 5 |

---

## 4. Veri setleri

### 4.1. Excel — Ön çalışma

İlk geliştirme aşamasında SmartestQA veritabanı yapısını içeren Excel dosyası kullanılmıştır.

- 830 kaynak satırı
- 13 gruplandırılmış doküman
- 6 chunk konfigürasyonu
- 3 vektör veritabanı

Excel satırları, ait oldukları çalışma sayfalarına göre birleştirilmiştir.

Bu aşamada geliştirilen deney altyapısı ve önceki sonuçlar korunmaktadır.

### 4.2. CSV — Ana deney

Ana deneylerde proje ortağından alınan anonimleştirilmiş CSV veri seti kullanılmaktadır.

| Kaynak | Açıklama | Kayıt |
|---|---|---:|
| DEF | Hata kayıtları | 26 |
| DOC | Dokümantasyon | 5 |
| REQ | Gereksinimler | 231 |
| TC | Test senaryoları | 174 |
| **Toplam** | | **436** |

DOC kayıtlarındaki HTML etiketleri temizlenmektedir.

Kısa kaynak kayıtları aynı kaynak türü içerisinde birleştirilerek token bazlı parçalama uygulanmaktadır.

Her chunk içerisinde orijinal kaynak kimlikleri ve karakter konumları metadata olarak korunmaktadır.

---

## 5. Chunk konfigürasyonları

| Konfigürasyon | Token | Overlap | CSV chunk sayısı |
|---|---:|---:|---:|
| `chunks_200_nov` | 200 | 0 | 134 |
| `chunks_200_ov` | 200 | 20 | 148 |
| `chunks_500_nov` | 500 | 0 | 55 |
| `chunks_500_ov` | 500 | 50 | 60 |
| `chunks_1000_nov` | 1000 | 0 | 28 |
| `chunks_1000_ov` | 1000 | 100 | 30 |
| **Toplam** | | | **455** |

- `nov` overlap kullanılmayan konfigürasyonları ifade eder.
- `ov` %10 overlap kullanılan konfigürasyonları ifade eder.
- Güncel CSV koleksiyonları `csv_v2_` ön ekini kullanır.
- Beklenen chunk sayıları kaynak metinlerden dinamik olarak hesaplanır.

Mevcut veri setinde üç veritabanı için toplam 1.365 vektör kaydı bulunmaktadır.

---

## 6. Ground Truth

Ana benchmark kapsamında 80 soru hazırlanmıştır.

| Kaynak | Soru sayısı |
|---|---:|
| REQ | 35 |
| TC | 25 |
| DEF | 12 |
| DOC | 8 |
| **Toplam** | **80** |

Her soru için ilgili kaynak kimliği ve cevabın bulunduğu metin tutulmaktadır.

Altı farklı parçalama konfigürasyonunda toplam 480 soru-konfigürasyon eşleştirmesi yapılmaktadır.

Cevabın birden fazla parçaya bölünmesi halinde en yüksek karakter kapsamına sahip parçalar doğru kabul edilmektedir.

Ground Truth eşleştirmelerinin proje ortağı tarafından doğrulanması beklenmektedir.

---

## 7. Benchmark metodolojisi

| Parametre | Değer |
|---|---:|
| Vektör veritabanı | 3 |
| Chunk konfigürasyonu | 6 |
| Kombinasyon | 18 |
| Tekrar sayısı | 3 |
| Soru sayısı | 80 |
| Isınma sorgusu | 5 |
| Toplam deney | 54 |
| Ölçülen arama | 4.320 |
| Kaydedilen sonuç | 21.600 |

Deneylerde aynı soru embedding'leri üç veritabanı için kullanılmaktadır.

Her tekrarda soru sırası kontrollü olarak karıştırılmakta ve veritabanı çalışma sırası değiştirilmektedir.

### Ölçülen metrikler

- Precision@5
- Recall@5
- MRR@5
- Ortalama arama gecikmesi
- p95 arama gecikmesi
- Minimum ve maksimum gecikme
- Embedding üretim süresi
- Vektör yazma süresi
- Depolama alanı

Recall@5 adıyla raporlanan ölçüm, ilk beş sonuç arasında en az bir doğru parça bulunan soruların oranıdır. Bu tanım Hit Rate@5 ile eşdeğerdir.

Metrikler SQL üzerinden hesaplanmakta ve Python tarafında doğrulanmaktadır.

---

## 8. Ana deney sonuçları

Aşağıdaki sonuçlar 436 kaynak kaydı, 80 soru ve üç tekrar kullanılan başlangıç deneyine aittir.

| Chunk | Recall@5 | MRR@5 | PGVector p95 | Qdrant p95 | ChromaDB p95 |
|---|---:|---:|---:|---:|---:|
| 200 nov | **%67,50** | **0,5140** | 48,710 ms | 32,580 ms | 3,717 ms |
| 200 ov | %62,50 | 0,4462 | 47,937 ms | 32,707 ms | 3,610 ms |
| 500 nov | %63,75 | 0,4000 | 48,400 ms | 32,297 ms | 3,580 ms |
| 500 ov | %51,25 | 0,3856 | 47,717 ms | 30,677 ms | 3,530 ms |
| 1000 nov | %50,00 | 0,3252 | 48,463 ms | 32,237 ms | 3,553 ms |
| 1000 ov | %45,00 | 0,3019 | 48,553 ms | 32,827 ms | 3,507 ms |

Tablodaki p95 değerleri üç tekrarın p95 ölçümlerinin ortalamasıdır.

### Temel bulgular

- En yüksek Recall@5 değeri 200 token ve overlapsiz konfigürasyonda elde edilmiştir.
- Üç veritabanında aynı Recall@5 ve MRR@5 değerleri gözlemlenmiştir.
- Bu deney ortamında en düşük arama gecikmesi ChromaDB'de ölçülmüştür.
- p95 gecikme hedefi karşılanmıştır.
- Recall@5 hedefi henüz karşılanmamıştır.

ChromaDB yerel gömülü modda, PostgreSQL ve Qdrant ise Docker servisleri üzerinden çalışmaktadır. Bağlantı mimarilerindeki farklılıklar gecikme sonuçlarını etkileyebilir.

### Yazma performansı

Altı konfigürasyonun toplam yazma sürelerinin üç tekrardaki ortalamaları aşağıda verilmiştir.

| Yöntem | Ortalama süre |
|---|---:|
| PGVector tek tek INSERT | 21,1485 sn |
| PGVector toplu INSERT | 0,8106 sn |
| Qdrant | 0,4469 sn |
| ChromaDB | 1,7931 sn |

PGVector toplu yazma işleminde yaklaşık 26,09 kat hızlanma ölçülmüştür.

### Depolama ölçümleri

| Veritabanı | Ölçülen alan |
|---|---:|
| PGVector | 8,2188 MiB |
| Qdrant | 8,1797 MiB |
| ChromaDB | 24,2877 MiB |

PGVector tablo ve indeks toplamı, Qdrant ayrılmış fiziksel disk alanı ve ChromaDB koleksiyon dosyalarının görünen boyutları kullanılmıştır.

Ölçüm kapsamları farklı olduğu için bu değerler doğrudan depolama verimliliği sıralaması olarak yorumlanmamalıdır.

---

## 9. Senkronizasyon ve hata yönetimi

Kaynak veriler değiştiğinde içerik özeti ve doküman sürümü üzerinden artımlı senkronizasyon gerçekleştirilmektedir.

### Senkronizasyon akışı

~~~mermaid
flowchart TD
    A[Kaynak kayıt değişikliği] --> B[PostgreSQL trigger]
    B --> C[Grup sürümünü artır]
    C --> D[Sync durumunu güncelle]
    D --> E[Chunk ve hash karşılaştırması]
    E --> F{İçerik değişti mi?}
    F -->|Evet| G[Yeni embedding üret]
    F -->|Hayır| H[Metadata güncelle]
    G --> I[Vektör veritabanlarını güncelle]
    H --> I
    I --> J[Kimlik ve içerik doğrulaması]
    J --> K[Sync durumunu kaydet]
~~~

### Sync durumları

| Durum | Açıklama |
|---|---|
| `indexed` | Güncel ve doğrulanmış kayıt |
| `stale` | Güncellenmesi gereken kayıt |
| `deleted` | Vektör veritabanından kaldırılması gereken kayıt |
| `failed` | Yazma işlemi başarısız kayıt |

### Hata yönetimi

- Yazma işlemleri en fazla üç kez denenir.
- Başarısız denemeler arasında artan bekleme süresi uygulanır.
- Üçüncü başarısızlıkta hata `error_log` tablosuna kaydedilir.
- Benchmark öncesinde uygun bulunmayan veritabanları deney dışında bırakılır.

### Eski kayıt etkisi deneyi — FR-06

Sekiz kaynağın güncel cevaplarının bulunmadığı kontrollü bir eski indeks simülasyonu hazırlanmıştır.

| Soru grubu | Eski Recall@5 | Güncel Recall@5 | Fark |
|---|---:|---:|---:|
| Tüm sorular | %63,75 | %67,50 | +3,75 puan |
| Etkilenen 8 soru | %0,00 | %62,50 | +62,50 puan |
| Diğer 72 soru | %70,83 | %68,06 | -2,78 puan |

Deney 200 token overlapsiz ayarında üç veritabanı ve üç tekrar ile gerçekleştirilmiştir.

Toplam 18 deney, 1.440 ölçülen arama ve 7.200 arama sonucu bulunmaktadır.

Gerçek geçmiş doküman sürümleri sağlanmadığından bu sonuçlar kontrollü simülasyona aittir.

---

## 10. Proje dizin yapısı

~~~text
ragbench/
├── data/                       # Yerel şirket verileri
├── queries/                    # Yerel Ground Truth dosyaları
├── exports/                    # Deney ve analiz çıktıları
├── sql/
│   ├── init.sql
│   ├── schema_v3.sql
│   ├── schema_csv.sql
│   ├── schema_csv_v2.sql
│   ├── schema_csv_sync.sql
│   └── csv_group_trigger.sql
├── src/
│   ├── db_config.py            # Merkezi bağlantı ayarları
│   ├── etl.py                  # Excel veri aktarımı
│   ├── load_csv.py             # CSV veri aktarımı
│   ├── chunker.py              # Token bazlı parçalama
│   ├── embedder.py             # BGE-M3 embedding
│   ├── vector_dbs.py           # Vektör DB bağlantıları
│   ├── index_csv.py            # CSV indeksleme
│   ├── gold_chunks.py          # Ground Truth eşleştirme
│   ├── benchmark_csv.py        # Ana benchmark
│   ├── benchmark_search.py     # Arama ve uygunluk kontrolü
│   ├── benchmark_writes.py     # Yazma performansı
│   ├── benchmark_stale.py      # Eski indeks deneyi
│   ├── init_csv_sync.py        # İlk sync kayıtları
│   ├── sync_csv.py             # Senkronizasyon yürütücüsü
│   ├── sync_plan.py            # Değişiklik analizi
│   ├── sync_retry.py           # Hata yönetimi
│   ├── sync_vectors.py         # Vektör güncelleme
│   ├── sync_write.py           # Doğrulanmış yazma
│   ├── runner.py               # Excel deney altyapısı
│   ├── metrics.py              # Metrikler
│   ├── cli.py                  # Komut satırı arayüzü
│   ├── dashboard.py            # Streamlit paneli
│   └── notifications.py        # Bildirimler
├── .env.example
├── .gitignore
├── docker-compose.yml
├── requirements.txt
└── README.md
~~~

---

## 11. Kurulum

Aşağıdaki adımlar yeni bir yerel kurulum için hazırlanmıştır.

### 11.1. Gereksinimler

- Python 3.11
- Docker Desktop
- Git
- PowerShell
- İlk model indirmesi için internet bağlantısı

### 11.2. Projeyi indirme

GitHub deposunun HTTPS adresini kullanarak projeyi klonlayın.

~~~powershell
git clone https://github.com/ahmetysff/ragbench.git
cd ragbench
~~~

### 11.3. Python ortamını hazırlama

~~~powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

### 11.4. Ortam değişkenleri

~~~powershell
Copy-Item .env.example .env
notepad .env
~~~

`POSTGRES_PASSWORD` alanındaki `CHANGE_ME` değerini kendi yerel PostgreSQL parolanızla değiştirin.

Mevcut bir PostgreSQL Docker volume kullanılıyorsa o veritabanının tanımlı parolası kullanılmalıdır.

`.env` dosyasını GitHub'a yüklemeyin.

### 11.5. Docker servisleri

~~~powershell
docker compose up -d
docker compose ps
~~~

PostgreSQL hazır olana kadar bekleyin.

~~~powershell
docker exec ragbench_postgres pg_isready -U postgres -d ragbench
~~~

| Servis | Bağlantı |
|---|---|
| PostgreSQL | localhost:5432 |
| Qdrant | localhost:6333 |
| Qdrant Dashboard | http://localhost:6333/dashboard |
| ChromaDB | Yerel `chroma_db` dizini |

Komutlar varsayılan kullanıcı ve veritabanı adlarını kullanmaktadır.

### 11.6. Veritabanı şemaları

Aşağıdaki komutları proje kök dizininde çalıştırın.

~~~powershell
$schemas = @(
    "sql/init.sql",
    "sql/schema_v3.sql",
    "sql/schema_csv.sql",
    "sql/schema_csv_v2.sql",
    "sql/schema_csv_sync.sql"
)

foreach ($schema in $schemas) {
    docker cp $schema ragbench_postgres:/tmp/ragbench_schema.sql

    if ($LASTEXITCODE -ne 0) {
        throw "SQL dosyasi kopyalanamadi: $schema"
    }

    docker exec ragbench_postgres psql -v ON_ERROR_STOP=1 -U postgres -d ragbench -f /tmp/ragbench_schema.sql

    if ($LASTEXITCODE -ne 0) {
        throw "SQL kurulumu basarisiz: $schema"
    }
}
~~~

### 11.7. Veri dosyaları

Şirket verileri ve soru içerikleri GitHub deposunda bulunmamaktadır.

Yetkili ekip üyelerinin aşağıdaki dosyaları kendi bilgisayarlarına yerleştirmeleri gerekir.

~~~text
data/ogrenci_metinler_temiz.csv
queries/smartestqa_portable.json
~~~

Gerekli klasörleri oluşturmak için:

~~~powershell
New-Item -ItemType Directory -Force data, queries, exports
~~~

### 11.8. BGE-M3 modelinin indirilmesi

İndeksleme ve benchmark dosyaları modeli yerel önbellekten kullanmaktadır.

İlk kurulumda modeli indirin.

~~~powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='BAAI/bge-m3')"
~~~

GPU zorunlu değildir. Mevcut deneyler CPU üzerinde gerçekleştirilmiştir.

### 11.9. CSV veri aktarımı

~~~powershell
python -u src/load_csv.py
python -u src/load_csv.py --check
~~~

Mevcut veri setinde beklenen sonuç 436 eşleşen kayıt ve sıfır eksik kayıttır.

### 11.10. Vektör indeksleme

~~~powershell
python -u src/index_csv.py
~~~

Bu işlem altı konfigürasyonda embedding üretir ve üç vektör veritabanına yazar.

Mevcut veri seti için beklenen toplam 455 chunk ve 1.365 vektördür.

### 11.11. İlk senkronizasyon kayıtları

~~~powershell
python -u src/init_csv_sync.py
~~~

Bu işlem boş sync tablosunun ilk kurulumu içindir. Mevcut sync kayıtları bulunan sistemlerde tekrar çalıştırılmamalıdır.

### 11.12. CSV grup tetikleyicisi

İlk veri aktarımı ve indeksleme tamamlandıktan sonra bir kez çalıştırın.

~~~powershell
docker cp sql/csv_group_trigger.sql ragbench_postgres:/tmp/csv_group_trigger.sql
docker exec ragbench_postgres psql -v ON_ERROR_STOP=1 -U postgres -d ragbench -f /tmp/csv_group_trigger.sql
~~~

### 11.13. Ground Truth yükleme

~~~powershell
python -u src/cli.py queries --file queries/smartestqa_portable.json
python -u src/gold_chunks.py
~~~

Portable soru dosyasındaki kaynak kimlikleri yerel PostgreSQL kayıtlarına otomatik eşleştirilir.

Beklenen sonuç 80 soru ve 480 soru-konfigürasyon eşleştirmesidir.

### 11.14. Benchmark öncesi kontrol

~~~powershell
python -u src/cli.py sync --check
python -u src/benchmark_search.py
~~~

### 11.15. Ana benchmark

~~~powershell
python -u src/benchmark_csv.py
~~~

Deneyler PostgreSQL içerisindeki `experiment` ve `result` tablolarına kaydedilir.

CSV çıktıları `exports/` dizinine oluşturulur.

---

## 12. Kullanılabilir komutlar

| İşlem | Komut |
|---|---|
| CLI yardımı | `python src/cli.py --help` |
| CSV kontrolü | `python src/load_csv.py --check` |
| CSV indeksleme | `python src/index_csv.py` |
| Ground Truth kontrolü | `python src/gold_chunks.py` |
| Arama kontrolü | `python src/benchmark_search.py` |
| Ana benchmark | `python src/benchmark_csv.py` |
| Yazma benchmark | `python src/benchmark_writes.py` |
| Sync kontrolü | `python src/cli.py sync --check` |
| Sync uygulama | `python src/cli.py sync --apply` |
| Tarih filtreli kontrol | `python src/cli.py sync --since 2026-11-30 --check` |
| Excel sync durumu | `python src/cli.py sync --excel` |
| Excel dashboard | `streamlit run src/dashboard.py` |

`--since` seçeneği Türkiye saatine göre değerlendirilir. Bekleyen sync kayıtları ayrıca kapsama alınır.

FR-06 eski indeks deneyinin yeniden çalıştırılması için yerel deney seçim JSON dosyası gereklidir. Bu dosya GitHub deposuna dahil edilmemiştir.

---

## 13. Veri gizliliği

Aşağıdaki dosyalar ve dizinler GitHub deposuna dahil edilmemektedir.

- Gerçek PostgreSQL bağlantı bilgilerini içeren `.env`
- Şirket kaynak verileri
- Ground Truth soru ve cevap dosyaları
- Yerel ChromaDB verileri
- Ham CSV deney çıktılarının bulunduğu `exports/` dizini
- Sanal ortam ve yedek dosyaları

Veri paylaşımı yalnızca yetkili ekip üyeleri arasında gerçekleştirilmelidir.

---

## 14. Geliştirme durumu

| Özellik | Durum |
|---|---|
| Excel veri aktarımı | Tamamlandı |
| CSV veri aktarımı | Tamamlandı |
| Token tabanlı chunking | Tamamlandı |
| BGE-M3 embedding | Tamamlandı |
| Üç vektör veritabanı | Tamamlandı |
| HNSW konfigürasyonu | Tamamlandı |
| Dinamik chunk sayıları | Tamamlandı |
| Ground Truth teknik eşleştirmesi | Tamamlandı |
| SQL metrik hesaplamaları | Tamamlandı |
| Üç tekrarlı benchmark | Tamamlandı |
| Yazma performansı ölçümü | Tamamlandı |
| Depolama ölçümü | Tamamlandı |
| Artımlı senkronizasyon | Tamamlandı |
| Trigger ve mantıksal silme | Tamamlandı |
| ERR-02 hata yönetimi | Tamamlandı |
| Eski indeks etkisi deneyi | Tamamlandı |
| CLI sync entegrasyonu | Tamamlandı |
| Ground Truth şirket doğrulaması | Beklemede |
| CSV dashboard entegrasyonu | Devam ediyor |
| CSV raporlama ve dışa aktarım | Devam ediyor |
| İndeksleme ve depolama metriklerinin deney kayıtlarına bağlanması | Devam ediyor |
| Nihai rapor ve sunum | Devam ediyor |

---

## 15. Bilinen kısıtlar

- Veri seti 436 kaynak kaydından oluşmaktadır.
- Ölçümler yerel bilgisayar ve CPU ortamında gerçekleştirilmiştir.
- Performans sonuçları donanım ve bağlantı mimarisine bağlıdır.
- Ground Truth setinin proje ortağı tarafından doğrulanması beklenmektedir.
- Mevcut Recall@5 değeri %80 hedefinin altındadır.
- Eski indeks deneyi kontrollü simülasyon kullanmaktadır.
- Streamlit dashboard ve bazı CLI komutları önceki Excel deney altyapısını kullanmaktadır.
- CSV deneyleri için bu dokümanda belirtilen doğrudan Python komutları kullanılmalıdır.
- Tamamen boş bir bilgisayarda kurulumun uçtan uca doğrulanması henüz tamamlanmamıştır.

---

**VTYS — Grup B-6 | SmartestQA RagBench**
