from typing import List, Set


def precision_at_k(retrieved_ids: List[int], gold_ids: Set[int], k: int) -> float:
    """İlk k sonuçta kaç tanesinin doğru (gold) döküman olduğunu ölçer."""
    if k <= 0 or not retrieved_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in gold_ids)
    return round(hits / k, 4)


def recall_at_k(retrieved_ids: List[int], gold_ids: Set[int], k: int) -> float:
    """Tüm doğru (gold) dökümanların yüzde kaçının ilk k sonuçta bulunduğunu ölçer."""
    if not gold_ids or not retrieved_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = len(set(top_k).intersection(gold_ids))
    return round(hits / len(gold_ids), 4)


def reciprocal_rank(retrieved_ids: List[int], gold_ids: Set[int]) -> float:
    """İlk doğru sonucun sırasına göre 1/sıra puanı verir (MRR için)."""
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in gold_ids:
            return round(1.0 / rank, 4)
    return 0.0