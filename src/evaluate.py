"""Değerlendirme: precision@k, recall@k, gecikme, yanlış alarm, teşhis metriği.

NEDEN: "Koşullu yöntem daha iyi" iddiası ancak aynı sentetik gerçeklik ve aynı
süreklilik kuralı üzerinde, sıralama temelli metriklerle sayıya bağlanırsa
anlamlıdır. precision@k / recall@k, "operasyon ekibi ilk k sayaca bakacak"
senaryosunu ölçer; tespit gecikmesi, alarmın işe yarama hızını; yanlış-alarmlı
temiz sayaç sayısı, güven maliyetini. Teşhis metriği ise tezi doğrudan test
eder: sabit eşiğin temiz sayaçlardaki nokta-alarmları yük dağılımının üst
yarısında mı yığılıyor? Evetse "sabit eşik yüksek yükte tetikliyor" cümlesi
kanıtlanmıştır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config


def rank_meters(summary: pd.DataFrame) -> list[str]:
    """Sayaçları skora (azalan), eşitlikte p95 büyüklüğe (azalan) göre sıralar."""
    ordered = summary.sort_values(
        ["score", "tiebreak"], ascending=[False, False], kind="mergesort"
    )
    return list(ordered["meter_id"])


def precision_recall_at_k(
    ranked: list[str], positives: set[str], k_max: int
) -> tuple[list[float], list[float]]:
    """k = 1..k_max için precision@k ve recall@k listeleri."""
    n_pos = len(positives)
    hits = np.cumsum([1 if m in positives else 0 for m in ranked[:k_max]])
    precision = [float(hits[k - 1] / k) for k in range(1, k_max + 1)]
    recall = [float(hits[k - 1] / n_pos) for k in range(1, k_max + 1)]
    return precision, recall


def method_metrics(summary: pd.DataFrame, meters: pd.DataFrame, cfg: Config) -> dict:
    """Bir yöntemin tüm metrikleri (metrics.json'daki yöntem-anahtarlı blok)."""
    merged = summary.merge(
        meters[["meter_id", "is_tampered", "t0", "beta"]], on="meter_id"
    )
    positives = set(merged.loc[merged["is_tampered"], "meter_id"])
    ranked = rank_meters(summary)
    precision, recall = precision_recall_at_k(ranked, positives, cfg.K_MAX)

    tampered = merged[merged["is_tampered"]]
    detected = tampered[tampered["first_alarm_ts"].notna()]
    delays_h = (
        (detected["first_alarm_ts"] - detected["t0"]).dt.total_seconds() / 3600.0
    )
    median_delay = float(delays_h.median()) if len(delays_h) else None

    clean = merged[~merged["is_tampered"]]
    false_alarm_count = int((clean["score"] > 0).sum())
    false_alarm_rate = float(false_alarm_count / len(clean)) if len(clean) else 0.0

    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "p_at_6": precision[5],
        "p_at_10": precision[9],
        "r_at_10": recall[9],
        "n_tampered": len(tampered),
        "n_tampered_detected": int(len(detected)),
        "median_delay_h": median_delay,
        "false_alarm_clean_count": false_alarm_count,
        "false_alarm_clean_rate": false_alarm_rate,
    }


def fixed_high_load_share(detected_fixed: pd.DataFrame, meters: pd.DataFrame) -> dict:
    """Teşhis metriği: sabit eşiğin TEMİZ sayaçlardaki nokta-alarmlarının,
    yük dağılımının üst yarısında (I_B medyan üstü) gerçekleşme payı."""
    median_load = float(detected_fixed["i_b"].median())
    clean_ids = set(meters.loc[~meters["is_tampered"], "meter_id"])
    alarms = detected_fixed[
        detected_fixed["point_alarm"] & detected_fixed["meter_id"].isin(clean_ids)
    ]
    share = float((alarms["i_b"] > median_load).mean()) if len(alarms) else None
    return {
        "median_load_i_b": median_load,
        "clean_point_alarm_count": int(len(alarms)),
        "high_load_share": share,
    }


def build_alarms_table(
    summaries: dict[str, pd.DataFrame], meters: pd.DataFrame
) -> pd.DataFrame:
    """outputs/alarms.csv içeriği: her yöntem × her sayaç için tek satır."""
    frames = []
    for method, summary in summaries.items():
        merged = summary.merge(
            meters[["meter_id", "is_tampered", "t0", "beta"]], on="meter_id"
        )
        merged["method"] = method
        merged["delay_h"] = (
            (merged["first_alarm_ts"] - merged["t0"]).dt.total_seconds() / 3600.0
        )
        frames.append(merged)
    alarms = pd.concat(frames, ignore_index=True)
    alarms = alarms.sort_values(["method", "score"], ascending=[True, False])
    return alarms[
        ["meter_id", "method", "score", "first_alarm_ts", "is_tampered", "t0", "beta", "delay_h"]
    ]


def print_summary_table(metrics: dict) -> None:
    """Konsola yöntem × metrik özet tablosu basar."""
    header = f"{'Yöntem':<14}{'P@6':>8}{'P@10':>8}{'R@10':>8}{'Med. gecikme (sa)':>20}{'Yanlış-alarmlı temiz':>24}"
    print()
    print(header)
    print("-" * len(header))
    for method in ("fixed", "conditional"):
        m = metrics[method]
        name = "sabit-eşik" if method == "fixed" else "koşullu-z"
        delay = f"{m['median_delay_h']:.1f}" if m["median_delay_h"] is not None else "—"
        print(
            f"{name:<14}{m['p_at_6']:>8.2f}{m['p_at_10']:>8.2f}{m['r_at_10']:>8.2f}"
            f"{delay:>20}{m['false_alarm_clean_count']:>24d}"
        )
    diag = metrics["diagnostic"]
    if diag["high_load_share"] is not None:
        print(
            f"\nTeşhis: sabit eşiğin temiz sayaçlardaki nokta-alarmlarının "
            f"%{100 * diag['high_load_share']:.1f}'i yük dağılımının üst yarısında "
            f"(medyan yük {diag['median_load_i_b']:.1f} A, {diag['clean_point_alarm_count']} alarm)."
        )
