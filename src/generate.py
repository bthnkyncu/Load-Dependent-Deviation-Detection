"""Sentetik veri üreteci: gerçek akım + iki bağımsız, gürültülü ölçüm.

NEDEN: Tezin kanıtı bu dosyada üretilen tek satırla başlar:
gürültü sigma(I) = a + b*I, yani ölçüm hatası YÜKLE ÖLÇEKLENİR.
100 A'da birkaç amperlik fark doğal tolerans iken 8 A'da aynı fark devasadır;
sabit mutlak eşiğin neden çöktüğünü bu heteroskedastik gürültü üretir.
Ayrıca iki cihaz farklı periyot ve jitter'la örneklediği için zamanlama
kayması da gerçekçi bir fark bileşeni olarak ortaya çıkar. Müdahale, yalnız
ölçüm-A'nın t0 sonrası beta ile çarpılmasıdır (cihaz az gösteriyor).
Tüm rastgelelik tek rng'den gelir: iki koşu birebir aynı çıktıyı verir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config


def _make_meters(cfg: Config, rng: np.random.Generator, start: pd.Timestamp) -> pd.DataFrame:
    """Sayaç tablosu: tip, taban akım, B-kalibrasyon çarpanı, müdahale bilgisi.

    Gün numaralandırması 1-tabanlıdır: "gün d 00:00" = start + (d-1) gün.
    t0 ~ U(gün 3 00:00, gün 6 00:00) → start + U(2, 5) gün.
    """
    n = cfg.N_METERS
    type_names = list(cfg.TYPES.keys())
    type_probs = list(cfg.TYPES.values())
    types = rng.choice(type_names, size=n, p=type_probs)

    base_medians = np.array([cfg.BASE_MEDIAN[t] for t in types])
    base = rng.lognormal(mean=np.log(base_medians), sigma=cfg.BASE_SIGMA)
    base = np.clip(base, cfg.BASE_CLIP[0], cfg.BASE_CLIP[1])

    calib_b = 1.0 + rng.normal(0.0, cfg.B_CALIB_SIGMA, size=n)

    n_tampered = int(round(cfg.TAMPER_FRAC * n))
    tampered_idx = rng.choice(n, size=n_tampered, replace=False)
    is_tampered = np.zeros(n, dtype=bool)
    is_tampered[tampered_idx] = True

    beta = np.full(n, np.nan)
    beta[tampered_idx] = rng.choice(cfg.TAMPER_BETA_CHOICES, size=n_tampered)

    t0 = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
    lo_days, hi_days = cfg.TAMPER_T0_RANGE_DAYS
    t0_offset_days = rng.uniform(lo_days - 1.0, hi_days - 1.0, size=n_tampered)
    t0[tampered_idx] = (start + pd.to_timedelta(t0_offset_days, unit="D")).values

    return pd.DataFrame(
        {
            "meter_id": [f"M{i:03d}" for i in range(n)],
            "type": types,
            "base_A": base,
            "calib_B": calib_b,
            "is_tampered": is_tampered,
            "beta": beta,
            "t0": t0,
        }
    )


def _make_true_current(cfg: Config, rng: np.random.Generator, meters: pd.DataFrame) -> np.ndarray:
    """1-dk ızgarada gerçek akım matrisi (N_METERS × T).

    I_true = base * profil(saat) * hafta_sonu_çarpanı * exp(AR1), alttan I_MIN kırpılır.
    Profil, 24 saatlik çarpanların dakikaya dairesel np.interp'iyle yumuşatılır.
    """
    n = cfg.N_METERS
    t_len = cfg.DAYS * 24 * 60
    grid_s = np.arange(t_len) * cfg.TRUE_FREQ_S

    hour_frac = (grid_s % 86400) / 3600.0
    day_idx = grid_s // 86400
    start_dow = pd.Timestamp(cfg.START_DATE).dayofweek
    is_weekend = ((start_dow + day_idx) % 7) >= 5

    # Tip başına: dairesel profil interpolasyonu (saat 24 = saat 0) + hafta sonu çarpanı
    mult_by_type: dict[str, np.ndarray] = {}
    for tname, prof in cfg.PROFILE.items():
        prof_closed = np.array(prof + [prof[0]])
        prof_min = np.interp(hour_frac, np.arange(25.0), prof_closed)
        weekend_mult = np.where(is_weekend, cfg.WEEKEND_FACTOR[tname], 1.0)
        mult_by_type[tname] = prof_min * weekend_mult

    mult = np.stack([mult_by_type[t] for t in meters["type"]])

    # AR(1) log-çarpan: eps_t = phi*eps_{t-1} + N(0, AR_SIGMA)
    w = rng.normal(0.0, cfg.AR_SIGMA, size=(n, t_len))
    eps = np.empty_like(w)
    eps[:, 0] = w[:, 0]
    for t in range(1, t_len):
        eps[:, t] = cfg.AR_PHI * eps[:, t - 1] + w[:, t]

    i_true = meters["base_A"].to_numpy()[:, None] * mult * np.exp(eps)
    return np.maximum(i_true, cfg.I_MIN)


def _sample_measurements(
    cfg: Config,
    rng: np.random.Generator,
    meters: pd.DataFrame,
    i_true: np.ndarray,
    start: pd.Timestamp,
    period_s: int,
    jitter_s: int,
    noise_a: float,
    noise_b: float,
    calib: np.ndarray,
    apply_tamper: bool,
    value_col: str,
) -> pd.DataFrame:
    """Bir cihazın okumaları: t_k = k*periyot + U(-jitter, +jitter).

    Değer, en yakın 1-dk ızgara noktasındaki gerçek akımdan alınır; müdahaleli
    sayaçta (yalnız ölçüm-A) t >= t0 için akım beta ile çarpılır; sonra
    heteroskedastik gürültü eklenir: değer = I*calib + N(0, a + b*I), clip(0).
    """
    n = cfg.N_METERS
    horizon_s = cfg.DAYS * 86400
    n_k = horizon_s // period_s + 1

    t = np.arange(n_k) * period_s + rng.uniform(-jitter_s, jitter_s, size=(n, n_k))
    valid = (t >= 0) & (t <= horizon_s)

    idx = np.rint(t / cfg.TRUE_FREQ_S).astype(np.int64)
    idx = np.clip(idx, 0, i_true.shape[1] - 1)
    values = i_true[np.arange(n)[:, None], idx]

    if apply_tamper:
        t0_s = (meters["t0"] - start).dt.total_seconds().to_numpy()
        t0_s = np.where(np.isnan(t0_s), np.inf, t0_s)
        beta = np.where(meters["is_tampered"].to_numpy(), meters["beta"].to_numpy(), 1.0)
        tamper_mask = t >= t0_s[:, None]
        values = np.where(tamper_mask, beta[:, None] * values, values)

    sigma = noise_a + noise_b * values
    measured = values * calib[:, None] + rng.normal(0.0, sigma)
    measured = np.maximum(measured, 0.0)

    counts = valid.sum(axis=1)
    meter_ids = np.array(meters["meter_id"], dtype=object)
    return pd.DataFrame(
        {
            "meter_id": np.repeat(meter_ids, counts),
            "ts": start + pd.to_timedelta(t[valid], unit="s"),
            value_col: measured[valid],
        }
    )


def generate(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Uçtan uca üretim: (df_a, df_b, meters) döndürür (bellek içinde).

    df_a(meter_id, ts, i_a): sayaç okumaları — müdahale burada etkir.
    df_b(meter_id, ts, i_b): bağımsız izleme cihazı — sayaç-başına küçük
    sistematik kalibrasyon çarpanı taşır, müdahaleden etkilenmez.
    """
    rng = np.random.default_rng(cfg.SEED)
    start = pd.Timestamp(cfg.START_DATE)

    meters = _make_meters(cfg, rng, start)
    i_true = _make_true_current(cfg, rng, meters)

    ones = np.ones(cfg.N_METERS)
    df_a = _sample_measurements(
        cfg, rng, meters, i_true, start,
        cfg.A_PERIOD_S, cfg.A_JITTER_S, cfg.A_NOISE_A, cfg.A_NOISE_B,
        calib=ones, apply_tamper=True, value_col="i_a",
    )
    df_b = _sample_measurements(
        cfg, rng, meters, i_true, start,
        cfg.B_PERIOD_S, cfg.B_JITTER_S, cfg.B_NOISE_A, cfg.B_NOISE_B,
        calib=meters["calib_B"].to_numpy(), apply_tamper=False, value_col="i_b",
    )
    return df_a, df_b, meters
