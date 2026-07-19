"""İki tespit yöntemi: sabit mutlak eşik ve yüke-koşullu robust-z.

NEDEN: Tezin karşılaştırma düzeneği burada kurulur. Ortak zemin, iki cihazın
okumalarının merge_asof ile (±120 s tolerans) hizalanması ve sapma = i_a - i_b.
Yöntem 1 sapmaya tek sabit eşik uygular; Yöntem 2 sapmanın YÜKE KOŞULLU
dağılımını kalibrasyon döneminden öğrenir (I_B decile kovaları, kova başına
medyan + MAD) ve robust-z skorlar. Süreklilik kuralı (12 okumada ≥ 8
nokta-alarm) İKİ YÖNTEME DE AYNEN uygulanır: kıyasın adil olmasının şartı
budur — fark eşiğin biçiminden gelmelidir, alarm sonrası işlemden değil.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config


def align(df_a: pd.DataFrame, df_b: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """A ve B okumalarını sayaç bazında en yakın zamanla eşler; sapmayı ekler.

    ts_b sütunu, eşleşen B okumasının zaman damgasıdır (|ts - ts_b| <= tolerans
    olduğu testle doğrulanır). Eşleşmeyen A okumaları atılır.
    """
    df_b = df_b.copy()
    df_b["ts_b"] = df_b["ts"]
    aligned = pd.merge_asof(
        df_a.sort_values("ts"),
        df_b.sort_values("ts"),
        on="ts",
        by="meter_id",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=cfg.ASOF_TOLERANCE_S),
    )
    aligned = aligned.dropna(subset=["i_b"])
    aligned["sapma"] = aligned["i_a"] - aligned["i_b"]
    return aligned.sort_values(["meter_id", "ts"]).reset_index(drop=True)


def split_calib_eval(aligned: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gün 1-2 kalibrasyon, kalanı (gün 3+) değerlendirme olarak ayırır."""
    calib_end = pd.Timestamp(cfg.START_DATE) + pd.Timedelta(days=cfg.CALIB_DAYS)
    calib = aligned[aligned["ts"] < calib_end].copy()
    evaluation = aligned[aligned["ts"] >= calib_end].copy()
    return calib, evaluation


def fit_load_bins(calib: pd.DataFrame, cfg: Config) -> tuple[np.ndarray, pd.DataFrame]:
    """Kalibrasyon dönemindeki I_B decile'larından kova kenarları ve kova
    başına (medyan, MAD) istatistiklerini çıkarır."""
    bin_labels, edges = pd.qcut(calib["i_b"], cfg.N_BINS, retbins=True, labels=False)
    dev = calib["sapma"]
    med = dev.groupby(bin_labels).median()
    abs_res = (dev - bin_labels.map(med)).abs()
    mad = abs_res.groupby(bin_labels).median()
    stats = pd.DataFrame(
        {
            "med": med,
            "mad": mad,
            "center": (edges[:-1] + edges[1:]) / 2.0,
        }
    )
    return edges, stats


def conditional_z(df: pd.DataFrame, edges: np.ndarray, stats: pd.DataFrame, cfg: Config) -> pd.Series:
    """Satırları kalibrasyon kenarlarıyla kovalar (kenar dışı → uç kovaya kırp)
    ve robust-z döndürür: z = (sapma - med) / (1.4826*mad + 1e-9)."""
    i_clipped = df["i_b"].clip(edges[0], edges[-1])
    bins = pd.cut(i_clipped, edges, labels=False, include_lowest=True)
    med = bins.map(stats["med"])
    mad = bins.map(stats["mad"])
    return (df["sapma"] - med) / (1.4826 * mad + 1e-9)


def add_persistence(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Süreklilik kuralı: sayaç bazında zaman sırasında, son PERSIST_WINDOW
    hizalı okumadaki nokta-alarm toplamı >= PERSIST_K ise satır kalıcı-alarm.

    df 'point_alarm' sütunu içermeli ve (meter_id, ts) sıralı olmalıdır.
    """
    rolling_sum = (
        df["point_alarm"]
        .astype("int64")
        .groupby(df["meter_id"], sort=False, observed=True)
        .rolling(cfg.PERSIST_WINDOW, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )
    df = df.copy()
    df["persist_alarm"] = rolling_sum >= cfg.PERSIST_K
    return df


def detect_fixed(evaluation: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Yöntem 1 — sabit eşik: nokta-alarm = |sapma| > FIXED_THRESHOLD_A."""
    df = evaluation.copy()
    df["point_alarm"] = df["sapma"].abs() > cfg.FIXED_THRESHOLD_A
    df["magnitude"] = df["sapma"].abs()
    return add_persistence(df, cfg)


def detect_conditional(
    calib: pd.DataFrame, evaluation: pd.DataFrame, cfg: Config
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Yöntem 2 — yüke-koşullu robust-z: nokta-alarm = |z| > Z_THRESHOLD."""
    edges, stats = fit_load_bins(calib, cfg)
    df = evaluation.copy()
    df["z"] = conditional_z(df, edges, stats, cfg)
    df["point_alarm"] = df["z"].abs() > cfg.Z_THRESHOLD
    df["magnitude"] = df["z"].abs()
    return add_persistence(df, cfg), edges, stats


def summarize_meters(detected: pd.DataFrame, meters: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Sayaç başına skor tablosu.

    score = değerlendirme dönemindeki kalıcı-alarm satır sayısı;
    eşitlik bozucu = p95(|magnitude|) (koşulluda |z|, sabitte |sapma|);
    first_alarm_ts = ilk kalıcı-alarm zamanı (yoksa NaT).
    """
    grouped = detected.groupby("meter_id", observed=True)
    score = grouped["persist_alarm"].sum()
    tiebreak = grouped["magnitude"].quantile(0.95)
    first_alarm = (
        detected[detected["persist_alarm"]].groupby("meter_id", observed=True)["ts"].min()
    )

    summary = pd.DataFrame({"meter_id": meters["meter_id"]})
    summary["score"] = summary["meter_id"].map(score).fillna(0).astype(int)
    summary["tiebreak"] = summary["meter_id"].map(tiebreak).fillna(0.0)
    summary["first_alarm_ts"] = summary["meter_id"].map(first_alarm)
    return summary
