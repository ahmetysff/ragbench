import time
from typing import List, Tuple
from FlagEmbedding import BGEM3FlagModel


class BGEM3Embedder:
    _instance = None

    def __new__(cls, model_name: str = "BAAI/bge-m3", use_fp16: bool = False):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.model_name = model_name
            cls._instance.model = BGEM3FlagModel(model_name, use_fp16=use_fp16)
        return cls._instance

    def embed_texts(self, texts: List[str], batch_size: int = 16) -> Tuple[List[List[float]], float]:
        """
        Verilen metin listesini 1024 boyutlu dense vektörlere dönüştürür.
        Dönüş: (vektör_listesi, gecen_sure_saniye)
        """
        if not texts:
            return [], 0.0

        start_time = time.perf_counter()
        output = self.model.encode(texts, batch_size=batch_size, return_dense=True)
        elapsed_s = time.perf_counter() - start_time

        vectors = output["dense_vecs"].tolist()
        return vectors, round(elapsed_s, 4)

    def embed_query(self, query: str) -> Tuple[List[float], float]:
        """Tek bir arama sorgusu için vektör ve gecikme süresi (ms) döner."""
        vectors, elapsed_s = self.embed_texts([query], batch_size=1)
        return vectors[0], round(elapsed_s * 1000, 2)


if __name__ == "__main__":
    embedder = BGEM3Embedder()
    ornekler = [
        "RagBench vektör veritabanı performans testi.",
        "HNSW indeksi ile kosinüs benzerliği araması.",
    ]
    vecs, sure = embedder.embed_texts(ornekler)
    print(f"{len(vecs)} metin vektöre dönüştürüldü.")
    print(f"Vektör boyutu: {len(vecs[0])}, Geçen süre: {sure} sn")