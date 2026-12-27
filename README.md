# RagBench — Vektör Veritabanı ve Chunk Stratejisi Karşılaştırması

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-336791)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)
![Model](https://img.shields.io/badge/Embedding-BGE--M3-orange)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-red)

**VTYS Projesi | Grup B-6 | SmartestQA**

RagBench, metinlerin nasıl parçalandığının ve kullanılan vektör veritabanının bilgi getirme doğruluğuna, arama gecikmesine, yazma süresine ve depolama maliyetine etkisini inceleyen bir benchmark sistemidir.

PGVector, Qdrant ve ChromaDB aynı embedding modeli ve soru seti kullanılarak karşılaştırılmıştır.

## Temel bulgular

| Ölçüm | Sonuç |
|---|---:|
| Ana veri seti | 436 kayıt |
| Doğrulanmış soru sayısı | 80 |
| Vektör veritabanı | 3 |
| Parçalama tasarımı | 2 |
| CSV konfigürasyonu | 12 |
| CSV deney kombinasyonu | 36 |
| En iyi birleştirilmiş Recall@5 | %67,50 |
| En iyi kayıt bazlı Recall@5 | %97,50 |
| Temel benchmark en kötü p95 | 1,82 ms |
| Sentetik ölçek testi en kötü p95 | 84,01 ms |

**En önemli bulgu:** Kısa ve bağımsız kayıtların ayrı dokümanlar olarak indekslenmesi, incelenen veri setinde en iyi Recall@5 değerini %67,50'den %97,50'ye yükseltmiştir.

Bu sonuç 30 yüzde puanlık bir iyileşmeye karşılık gelmektedir.

### Dashboard'u hızlıca çalıştırma

Python ortamı hazırlandıktan sonra proje ana dizininde aşağıdaki komut çalıştırılabilir.

~~~powershell
python -m streamlit run src/dashboard.py
~~~

Temel Excel ve CSV sonuçları depoda bulunan özet dosyalardan okunur. Bu sonuçların görüntülenmesi için yeniden embedding üretilmesi veya veritabanlarının çalıştırılması gerekmez.

Ek deney grafiklerinin görüntülenmesi için ilgili yerel `exports/` dosyaları gereklidir.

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
    C --> D[Birleştirilmiş veya kayıt bazlı tasarım]
    D --> E[Tasarım başına 6 chunk ayarı]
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

Excel veri seti ilk geliştirme ve demo aşamasında kullanılmıştır.

Excel V2 deneyinde güncel veri aktarım yöntemleri uygulanarak performans ölçümleri tekrarlanmıştır.

| Parametre | Değer |
|---|---:|
| Kaynak satırı | 830 |
| Gruplandırılmış doküman | 13 |
| Soru | 5 |
| Toplam chunk | 1.083 |
| Konfigürasyon | 6 |
| Deney | 54 |
| Ölçülen arama | 270 |
| En yüksek Recall@5 | %70 |

Sonuç dosyası `benchmark_results_excel_v2.csv` olarak saklanmaktadır.

Excel ve CSV veri setleri farklı soru kümelerine ve değerlendirme yöntemlerine sahiptir. Doğruluk oranları doğrudan karşılaştırılmamalıdır.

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

## 5. Parçalama tasarımları ve konfigürasyonlar

CSV veri seti iki farklı yöntemle indekslenmiştir.

### 5.1. Birleştirilmiş tasarım

Aynı türdeki kayıtlar tek bir uzun metinde birleştirilir. Daha sonra bu metin belirlenen token sınırlarına göre parçalara ayrılır.

Bir parça birden fazla kaydın içeriğini taşıyabilir. Bir kaydın cevabı da iki farklı parçaya bölünebilir.

### 5.2. Kayıt bazlı tasarım

Her kayıt ayrı bir doküman olarak değerlendirilir. Kısa kayıtlar olduğu gibi korunur. Yalnızca token sınırını aşan kayıtlar bölünür.

Bu yöntem, bağımsız gereksinimlerin ve test kayıtlarının kendi bağlamlarını korumasını sağlar.

### 5.3. Chunk konfigürasyonları

| Birleştirilmiş ID | Kayıt bazlı ID | Token | Overlap | Birleştirilmiş chunk | Kayıt bazlı chunk |
|---:|---:|---:|---:|---:|---:|
| 1 | 7 | 200 | 0 | 134 | 463 |
| 2 | 8 | 200 | 20 | 148 | 465 |
| 3 | 9 | 500 | 0 | 55 | 443 |
| 4 | 10 | 500 | 50 | 60 | 443 |
| 5 | 11 | 1000 | 0 | 28 | 438 |
| 6 | 12 | 1000 | 100 | 30 | 438 |
| | | | **Toplam** | **455** | **2.690** |

- `nov` örtüşme kullanılmayan ayarları ifade eder.
- `ov` %10 örtüşme kullanılan ayarları ifade eder.
- Birleştirilmiş koleksiyonlar `csv_v2_chunks_` ön ekini kullanır.
- Kayıt bazlı koleksiyonlar `csv_v2_rec_chunks_` ön ekini kullanır.
- Chunk sayıları kaynak metinlerin uzunluğuna bağlıdır.

Birleştirilmiş tasarımın senkronizasyon altyapısında 455 chunk için üç veritabanında toplam 1.365 takip kaydı bulunmaktadır.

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

### Ground Truth doğrulaması

Şirket tarafından 80 sorunun tamamının temel doğru cevap eşleşmeleri doğrulanmıştır. Ayrıca 34 soruda başka kayıtların da doğru cevabı içerdiği bildirilmiştir.

Değerlendirmede üç farklı kabul ölçütü kullanılmaktadır.

| Ölçüt | Açıklama |
|---|---|
| Sıkı | Başlangıçta belirlenen doğru kayıt kabul edilir. |
| Şirket onaylı | Şirket tarafından doğrulanan alternatif doğru kayıtlar da kabul edilir. |
| Kısmi | Cevabın bir bölümünü içeren kayıtlar da değerlendirmeye alınır. |

Temel benchmark sonuçlarında sıkı ölçüt kullanılmıştır.

Birleştirilmiş tasarımda cevap birden fazla parçaya bölündüğünde karakter kapsamı üzerinden doğru parça eşleştirmesi yapılmaktadır.

Alternatif cevapların yeniden değerlendirilmesi `src/rescore_alt_gold.py` üzerinden gerçekleştirilir.

Şirkete ait alternatif cevap dosyaları GitHub deposunda paylaşılmamaktadır.

---

## 7. Benchmark metodolojisi

| Parametre | Birleştirilmiş | Kayıt bazlı | Toplam |
|---|---:|---:|---:|
| Konfigürasyon | 6 | 6 | 12 |
| Veritabanı | 3 | 3 | 3 farklı DB |
| Kombinasyon | 18 | 18 | 36 |
| Tekrar | 3 | 3 | 3 |
| Soru | 80 | 80 | 80 farklı soru |
| Deney | 54 | 54 | 108 |
| Ölçülen arama | 4.320 | 4.320 | 8.640 |

Toplamlar iki CSV tasarımının deney planını ifade eder. Excel ve ek performans deneyleri bu sayılara dahil değildir.

Her sorguda en yakın beş sonuç istenir. Embedding üretimi yerel BGE-M3 modeli ile gerçekleştirilir.

### Ölçülen metrikler

| Metrik | Açıklama | Tercih |
|---|---|---|
| Recall@5 | İlk beş sonuç içinde doğru cevabı bulan soruların oranı | Yüksek |
| Precision@5 | İlk beş sonuç içindeki ilgili parçaların oranı | Yüksek |
| MRR@5 | İlk doğru sonucun sırasının tersinin sorgular üzerindeki ortalaması | Yüksek |
| Ortalama gecikme | Bir aramanın ortalama tamamlanma süresi | Düşük |
| p95 gecikme | Aramaların %95'inin tamamlandığı süre eşiği | Düşük |
| Yazma süresi | Vektörlerin veritabanına aktarılma süresi | Düşük |
| Embedding süresi | Metinlerin vektöre dönüştürülme süresi | Düşük |
| Depolama | Ölçülen tablo, indeks veya koleksiyon alanı | Düşük |

CSV benchmark içerisinde Recall@5 olarak raporlanan ölçüm, en az bir doğru sonuç bulunmasına dayanan Hit Rate@5 tanımıyla eşdeğerdir.

Arama gecikmesi, önceden üretilmiş sorgu vektörü ile yapılan aramayı kapsar. Uçtan uca bir dil modeli cevap üretim süresi değildir.

---

## 8. Ana deney sonuçları

### 8.1. Tasarımların karşılaştırılması

Aşağıdaki tablo her ayar için üç veritabanının ortalama Recall@5 değerlerini göstermektedir.

| Token | Overlap | Birleştirilmiş | Kayıt bazlı |
|---:|---:|---:|---:|
| 200 | 0 | %67,50 | %97,50 |
| 200 | 20 | %62,50 | %96,25 |
| 500 | 0 | %63,75 | %97,50 |
| 500 | 50 | %51,25 | %97,50 |
| 1000 | 0 | %50,00 | %97,50 |
| 1000 | 100 | %45,00 | %97,08 |

### 8.2. Şirket hedefleri

| Hedef | Ölçüm | Durum |
|---|---|---|
| Recall@5 ≥ %80 — Birleştirilmiş | 0/18 kombinasyon | Sağlanamadı |
| Recall@5 ≥ %80 — Kayıt bazlı | 18/18 kombinasyon | Sağlandı |
| p95 < 300 ms | En yüksek 1,82 ms | Sağlandı |

### 8.3. Veritabanı karşılaştırması

Kayıt bazlı tasarımın altı konfigürasyonu üzerinden hesaplanan değerler aşağıdadır.

| Veritabanı | Ort. arama (ms) | En yüksek p95 (ms) | Ort. yazma (sn) | Ort. Recall@5 |
|---|---:|---:|---:|---:|
| PGVector | 0,715 | 1,190 | 0,502 | %97,29 |
| Qdrant | 1,060 | 1,340 | 0,190 | %97,08 |
| ChromaDB | 1,390 | 1,720 | 1,660 | %97,29 |

### 8.4. Alternatif doğru cevapların etkisi

Birleştirilmiş tasarımın en iyi Recall@5 sonucu, kullanılan kabul ölçütüne göre değişmektedir.

| Değerlendirme ölçütü | En iyi sonuç |
|---|---:|
| Sıkı | %67,50 |
| Şirket onaylı alternatifler | %77,50 |
| Kısmi kayıtlar dahil | %82,50 |

Kayıt bazlı tasarım sıkı ölçütte dahi %80 hedefini karşılamaktadır. Kısmi kayıtların dahil edildiği sonuçlar ayrı bir analiz olarak değerlendirilmelidir.

### 8.5. Performans optimizasyonları

| Sistem | Uygulanan yöntem |
|---|---|
| PGVector | Toplu yazma ve binary sorgu vektörü aktarımı |
| Qdrant | Arama işlemlerinde gRPC |
| ChromaDB | Yerel kalıcı koleksiyonlar |

PGVector için gerçekleştirilen ayrı yazma deneyinde toplu aktarım, tek tek INSERT yöntemine göre yaklaşık 26 kat hızlanma sağlamıştır.

Excel V2 arama testinde Qdrant gRPC aktarımı, REST yöntemine göre yaklaşık 4,5 kat hızlanmıştır.

Bu hızlanma oranları ilgili kontrollü deneylere aittir ve farklı sistemlere doğrudan genellenemez.

### 8.6. Depolama ölçümleri

Depolama değerleri veritabanlarının farklı fiziksel depolama yöntemlerinden, indekslerinden, günlük dosyalarından ve ortak metadata alanlarından etkilenebilir.

Özellikle Qdrant için görünen dosya boyutu ile fiziksel olarak ayrılmış disk alanı farklı olabilir. ChromaDB ortak SQLite dosyası nedeniyle koleksiyon bazlı ölçümlerde ek sınırlamalara sahiptir.

### 8.7. Modül filtresi deneyi

Veri setinde tek proje bulunduğu için proje filtresine alternatif olarak M01–M20 modül kodları kullanılmıştır.

- Kayıt bazlı 200 token, 0 overlap konfigürasyonu kullanılmıştır.
- Filtreli ve filtresiz arama sonuçları karşılaştırılmıştır.
- PGVector iterative scan seçeneği ayrıca değerlendirilmiştir.
- Genel karşılaştırmada en yüksek p95 gecikmesi 5,96 ms olarak ölçülmüştür.
- Qdrant M06 filtresinde 240 sorguda beklenenden az sonuç gözlemlenmiştir.

Deney betiği `src/benchmark_module_filter.py` dosyasıdır.

### 8.8. Sentetik ölçek testi

463 chunk içeren koleksiyon kontrollü şekilde çoğaltılarak daha büyük veri hacimlerindeki arama davranışı incelenmiştir.

| Varyant | 463 chunk | 4.630 chunk | 23.150 chunk |
|---|---:|---:|---:|
| PGVector | 2,22 ms | 13,61 ms | 52,03 ms |
| PGVector iterative | 2,39 ms | 13,38 ms | 21,90 ms |
| Qdrant | 4,50 ms | 2,82 ms | 2,42 ms |
| ChromaDB | 35,01 ms | 49,24 ms | 84,01 ms |

Tablo her ölçekte gözlemlenen en kötü p95 değerlerini göstermektedir.

En büyük ölçekte ChromaDB filtreli sorgularında 6 hata gözlemlenmiştir. Gecikme hedefinin sağlanması tüm sorguların hatasız tamamlandığı anlamına gelmez.

Sentetik çoğaltma yalnızca gecikme ve hata davranışını incelemek için kullanılmıştır. Bu deneyden gerçek veri çeşitliliğine ilişkin doğruluk sonucu çıkarılmamaktadır.

Deney betiği `src/benchmark_scale.py` dosyasıdır.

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
│   ├── benchmark_record.py     # Kayıt bazlı benchmark
│   ├── benchmark_excel_v2.py   # Güncel Excel deneyi
│   ├── benchmark_scale.py      # Ölçek deneyleri
│   ├── benchmark_module_filter.py
│   ├── rescore_alt_gold.py     # Alternatif cevaplar
│   ├── check_data_cleanliness.py
│   ├── export_results_csv.py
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
├── benchmark_results.csv
├── benchmark_results_excel_v2.csv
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
if (!(Test-Path .env)) { Copy-Item .env.example .env }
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

### 11.15. Birleştirilmiş CSV benchmark

~~~powershell
python -u src/benchmark_csv.py
~~~

Deneyler PostgreSQL içerisindeki `experiment` ve `result` tablolarına kaydedilir.

CSV çıktıları `exports/` dizinine oluşturulur.

---

### 11.16. Kayıt bazlı benchmark

Gerekli yerel veriler ve veritabanı altyapısı hazırlandıktan sonra kayıt bazlı deney aşağıdaki komutla çalıştırılır.

~~~powershell
python -u src/benchmark_record.py
~~~

Deney betikleri veritabanlarına kayıt yazabilir. Mevcut deneylerin korunması gerekiyorsa çalıştırmadan önce yedek alınmalıdır.

### 11.17. Dashboard

~~~powershell
python -m streamlit run src/dashboard.py
~~~

Panel varsayılan olarak `http://localhost:8501` adresinde açılır.

| Sekme | İçerik |
|---|---|
| Özet | Şirket hedefleri ve en iyi sonuçlar |
| Tasarım karşılaştırması | Birleştirilmiş ve kayıt bazlı tasarım |
| Veritabanı karşılaştırması | Arama, yazma, doğruluk ve depolama |
| Modül filtresi | Filtreli ve filtresiz arama |
| Ölçek testi | Artan veri hacminin gecikmeye etkisi |
| Tablolar | Deney sonuçları ve dışa aktarma |

Yan menüden veri seti ve veritabanı seçimi yapılabilir. İlk demo veri seti ayrı bir görünümde sunulmaktadır.

Sonuçlar CSV, XLSX, JSON ve XML biçimlerinde dışa aktarılabilir.

#### Dashboard veri kaynakları

| Dosya | Kullanım |
|---|---|
| `benchmark_results.csv` | Ana CSV deneyleri |
| `benchmark_results_excel_v2.csv` | Excel V2 deneyleri |
| `exports/rescore_alt_gold_*.csv` | Alternatif doğru cevaplar |
| `exports/module_filter_*.csv` | Modül filtresi |
| `exports/scale_benchmark_*.csv` | Ölçek testleri |

Dashboard ek deneyler için eşleşen en güncel dosyayı okur. Bu dosyalar bulunmadığında ilgili bölümlerde bilgilendirme mesajı gösterilir.

> [!IMPORTANT]
> `src/export_results_csv.py` PostgreSQL'deki deneylerden ana sonuç dosyasını yeniden oluşturur. Yerel veritabanında tüm deneyler bulunmuyorsa mevcut sonuç dosyasının üzerine eksik sonuçlar yazılabilir. Hazır dashboard'u görüntülemek için bu komut gerekli değildir.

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
| Dashboard | `python -m streamlit run src/dashboard.py` |
| Kayıt bazlı deney | `python src/benchmark_record.py` |
| Excel V2 deneyi | `python src/benchmark_excel_v2.py` |
| Veri temizliği kontrolü | `python src/check_data_cleanliness.py` |
| Alternatif cevap analizi | `python src/rescore_alt_gold.py` |
| Modül filtresi | `python src/benchmark_module_filter.py` |
| Ölçek testi | `python src/benchmark_scale.py` |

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

- `ogrenci_modul_kodu.csv` ve `gt_alternatives.json` dosyaları GitHub'a yüklenmemelidir.
- Embedding işlemleri yerel ortamda gerçekleştirilir.
- Raporlarda ham şirket metinleri paylaşılmaz.
- Örnekler gerektiğinde kısa ve maskelenmiş şekilde kullanılır.
- Şirket verileri proje dönemi sonunda belirlenen saklama kurallarına göre silinmelidir.

---

## 14. Geliştirme durumu

| Özellik | Durum |
|---|---|
| Excel ve CSV veri aktarımı | Tamamlandı |
| İki farklı parçalama tasarımı | Tamamlandı |
| 12 CSV konfigürasyonu | Tamamlandı |
| Yerel BGE-M3 embedding | Tamamlandı |
| PGVector, Qdrant ve ChromaDB | Tamamlandı |
| Ground Truth şirket doğrulaması | Tamamlandı |
| SQL ve Python metrik hesaplamaları | Tamamlandı |
| Temel benchmark deneyleri | Tamamlandı |
| Binary ve gRPC optimizasyonları | Tamamlandı |
| Yazma performansı deneyleri | Tamamlandı |
| Depolama ölçümleri | Tamamlandı |
| Birleştirilmiş tasarım senkronizasyonu | Tamamlandı |
| Trigger ve mantıksal silme | Tamamlandı |
| ERR-02 hata yönetimi | Tamamlandı |
| Eski indeks etkisi deneyi | Tamamlandı |
| Modül filtresi | Tamamlandı |
| Sentetik ölçek testi | Tamamlandı |
| Dashboard ve dışa aktarım | Tamamlandı |
| Nihai rapor ve sunum | Hazırlık aşamasında |

---

## 15. Bilinen kısıtlar

- Ana veri seti 436 kayıt ve 80 sorudan oluşmaktadır.
- Excel ön çalışmasında yalnızca 5 soru bulunmaktadır.
- Şirketin test artığı olarak bildirdiği 116 REQ kaydı ana indekste korunmuştur.
- Birleştirilmiş tasarım sıkı ölçütte %80 Recall@5 hedefini sağlayamamıştır.
- Kayıt bazlı tasarımın başarısı veri setindeki kısa ve bağımsız kayıtların yapısıyla ilişkilidir.
- Performans ölçümleri donanım, bağlantı protokolü ve çalışma ortamına bağlıdır.
- Modül filtresi gerçek çok projeli bir ortamın tüm özelliklerini temsil etmez.
- Sentetik ölçek testinde gerçek veri çeşitliliği artırılmamıştır.
- Qdrant modül filtresinde eksik sonuçlar, ChromaDB ölçek testinde sorgu hataları gözlemlenmiştir.
- Yerel deney dosyaları gizlilik nedeniyle GitHub deposuna dahil edilmemektedir.
- Temiz bir sistem ortamında kurulum sürecinin uçtan uca doğrulanması henüz tamamlanmamıştır.

---

**VTYS — Grup B-6 | SmartestQA RagBench**
