"""5 çekirdek test — küçük konfigürasyonla hızlı koşar.

NEDEN: Tez, üretecin ve tespit zincirinin dört kritik özelliğine yaslanır:
(1) determinizm — aynı seed birebir aynı veri; (2) heteroskedastisite —
gürültü gerçekten yükle ölçekleniyor mu (projenin varlık sebebi);
(3) hizalama toleransı — 120 s dışı eşleşme sızmıyor mu; (4) kalibrasyon
sağlığı — robust-z temiz veride gerçekten ~N(0,1) mi. (5) Duman testi ise
zincirin uçtan uca çalıştığını ve müdahalelileri öne sıraladığını doğrular.
Küçük konfigürasyon: N_METERS=20, DAYS=4, 2 müdahaleli zorunlu.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.config import Config
from src.detect import (
    align,
    conditional_z,
    detect_conditional,
    detect_fixed,
    fit_load_bins,
    split_calib_eval,
    summarize_meters,
)
from src.evaluate import rank_meters
from src.generate import generate


def small_config() -> Config:
    """Küçük ve hızlı konfigürasyon: 20 sayaç, 4 gün, 2 müdahaleli (0.10*20).

    t0 aralığı (3.0, 3.5): müdahale gün 3'ün ilk yarısında başlar, böylece
    4 günlük ufukta değerlendirme dönemine en az 1.5 gün müdahaleli veri düşer.
    """
    return replace(
        Config(),
        N_METERS=20,
        DAYS=4,
        TAMPER_FRAC=0.10,
        TAMPER_T0_RANGE_DAYS=(3.0, 3.5),
        K_MAX=10,
    )


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Modül boyunca bir kez üretilen küçük veri seti."""
    return generate(small_config())


def test_repeatability(data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> None:
    """Aynı seed → satır sayısı, toplamlar ve ilk 5 değer birebir aynı."""
    df_a1, df_b1, meters1 = data
    df_a2, df_b2, meters2 = generate(small_config())

    assert len(df_a1) == len(df_a2)
    assert len(df_b1) == len(df_b2)
    assert df_a1["i_a"].sum() == df_a2["i_a"].sum()
    assert df_b1["i_b"].sum() == df_b2["i_b"].sum()
    np.testing.assert_array_equal(df_a1["i_a"].head(5), df_a2["i_a"].head(5))
    np.testing.assert_array_equal(df_b1["i_b"].head(5), df_b2["i_b"].head(5))
    pd.testing.assert_frame_equal(meters1, meters2)


def test_heteroskedasticity(data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> None:
    """Temiz sayaçlarda sapmanın std'si düşük yükte, yüksek yükten anlamlı
    küçük olmalı (en az 1.5×). Sapma = i_a - i_b, ölçüm gürültüsü artığının
    doğrudan gözlenebilir vekilidir (gerçek akım iki taraftan sadeleşir)."""
    cfg = small_config()
    df_a, df_b, meters = data
    aligned = align(df_a, df_b, cfg)
    clean_ids = set(meters.loc[~meters["is_tampered"], "meter_id"])
    clean = aligned[aligned["meter_id"].isin(clean_ids)]

    low_cut = clean["i_b"].quantile(0.10)
    high_cut = clean["i_b"].quantile(0.90)
    std_low = clean.loc[clean["i_b"] <= low_cut, "sapma"].std()
    std_high = clean.loc[clean["i_b"] >= high_cut, "sapma"].std()

    assert std_high >= 1.5 * std_low, f"std_high={std_high:.3f}, std_low={std_low:.3f}"


def test_alignment_tolerance(data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> None:
    """Hiçbir eşleşmiş çiftte |Δt| > 120 s olmamalı; 10 dk'lık yapay B-boşluğu
    açıldığında boşluğun derinliklerinde eşleşme üretilmemeli."""
    cfg = small_config()
    df_a, df_b, _meters = data

    aligned = align(df_a, df_b, cfg)
    dt = (aligned["ts"] - aligned["ts_b"]).abs()
    assert dt.max() <= pd.Timedelta(seconds=cfg.ASOF_TOLERANCE_S)

    # Yapay boşluk: M000'ın B okumalarından 10 dakikalık dilimi çıkar
    meter = "M000"
    gap_start = pd.Timestamp(cfg.START_DATE) + pd.Timedelta(days=1)
    gap_end = gap_start + pd.Timedelta(minutes=10)
    in_gap = (
        (df_b["meter_id"] == meter) & (df_b["ts"] >= gap_start) & (df_b["ts"] < gap_end)
    )
    assert in_gap.sum() > 0, "boşluk açılacak okuma bulunamadı"
    aligned_gap = align(df_a, df_b[~in_gap], cfg)

    # Boşluk kenarından tolerans kadar içeride hiçbir eşleşme kalmamalı
    tol = pd.Timedelta(seconds=cfg.ASOF_TOLERANCE_S)
    deep = aligned_gap[
        (aligned_gap["meter_id"] == meter)
        & (aligned_gap["ts"] > gap_start + tol)
        & (aligned_gap["ts"] < gap_end - tol)
    ]
    assert len(deep) == 0


def test_calibration_health(data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> None:
    """Temiz sayaçların kalibrasyon-dönemi robust-z'si: medyan ≈ 0 (|.|<0.1)
    ve MAD-ölçekli yayılım ≈ 1 (0.7–1.3 bandı)."""
    cfg = small_config()
    df_a, df_b, meters = data
    aligned = align(df_a, df_b, cfg)
    calib, _evaluation = split_calib_eval(aligned, cfg)

    edges, stats = fit_load_bins(calib, cfg)
    clean_ids = set(meters.loc[~meters["is_tampered"], "meter_id"])
    clean_calib = calib[calib["meter_id"].isin(clean_ids)]
    z = conditional_z(clean_calib, edges, stats, cfg)

    assert abs(z.median()) < 0.1
    spread = 1.4826 * (z - z.median()).abs().median()
    assert 0.7 <= spread <= 1.3, f"spread={spread:.3f}"


def test_smoke_end_to_end(data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> None:
    """Uçtan uca koşu: koşullu yöntemin sıralamasında 2 müdahaleli sayaç
    ilk 4'ün içinde olmalı."""
    cfg = small_config()
    df_a, df_b, meters = data
    aligned = align(df_a, df_b, cfg)
    calib, evaluation = split_calib_eval(aligned, cfg)

    detected_fixed = detect_fixed(evaluation, cfg)
    detected_cond, _edges, _stats = detect_conditional(calib, evaluation, cfg)
    assert {"point_alarm", "persist_alarm"} <= set(detected_fixed.columns)

    summary_cond = summarize_meters(detected_cond, meters, cfg)
    ranked = rank_meters(summary_cond)
    tampered_ids = set(meters.loc[meters["is_tampered"], "meter_id"])
    assert len(tampered_ids) == 2
    assert tampered_ids <= set(ranked[:4]), f"ilk 4: {ranked[:4]}"
