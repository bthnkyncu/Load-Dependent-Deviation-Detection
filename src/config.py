"""Proje sabitleri — tek gerçek kaynak.

NEDEN: Bu projenin tezi "sabit mutlak eşik yapısal olarak hatalıdır" cümlesine
dayanır ve bu tez sayılarla kurulur: gürültü modeli sigma(I) = a + b*I,
eşikler, kova sayısı, süreklilik parametreleri... Hepsi tek bir dataclass'ta
durur ki üretimden tespite ve testlere kadar her modül AYNI değerleri görsün,
iki koşu birebir aynı çıktıyı versin (determinizm) ve testler küçük bir
konfigürasyon türetebilsin (dataclasses.replace). Global durum yok; Config
elden ele geçer.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:
    """Tüm tasarım sabitleri (spec bölüm 2 ile birebir)."""

    SEED: int = 42
    N_METERS: int = 200
    DAYS: int = 7                      # gün 1-2 kalibrasyon, gün 3-7 değerlendirme
    TRUE_FREQ_S: int = 60              # gerçek akımın üretildiği ızgara: 1 dakika

    # Sayaç tipleri ve olasılıkları
    TYPES: dict[str, float] = field(
        default_factory=lambda: {"konut": 0.5, "ofis": 0.3, "sanayi": 0.2}
    )
    # Taban akım (A): lognormal(mu=ln(m), sigma=0.4), [2, 150] aralığına kırp
    BASE_MEDIAN: dict[str, float] = field(
        default_factory=lambda: {"konut": 8.0, "ofis": 25.0, "sanayi": 60.0}
    )
    BASE_SIGMA: float = 0.4
    BASE_CLIP: tuple[float, float] = (2.0, 150.0)

    # 24 saatlik profil çarpanları (saat 0..23; dakikaya np.interp ile yumuşat,
    # saat 23→0 geçişi dairesel interpolasyonla sürekli olsun)
    PROFILE: dict[str, list[float]] = field(
        default_factory=lambda: {
            "konut":  [0.35, 0.32, 0.30, 0.30, 0.32, 0.40, 0.60, 0.90, 0.80, 0.65, 0.60, 0.62,
                       0.65, 0.62, 0.60, 0.65, 0.80, 1.10, 1.40, 1.50, 1.45, 1.30, 0.90, 0.50],
            "ofis":   [0.25, 0.25, 0.25, 0.25, 0.25, 0.30, 0.50, 0.90, 1.30, 1.40, 1.40, 1.35,
                       1.30, 1.35, 1.40, 1.40, 1.30, 1.00, 0.60, 0.40, 0.30, 0.28, 0.26, 0.25],
            "sanayi": [0.95, 0.95, 0.95, 0.95, 0.95, 1.00, 1.05, 1.10, 1.10, 1.10, 1.10, 1.05,
                       1.05, 1.10, 1.10, 1.10, 1.05, 1.00, 1.00, 0.98, 0.96, 0.95, 0.95, 0.95],
        }
    )
    WEEKEND_FACTOR: dict[str, float] = field(
        default_factory=lambda: {"konut": 1.10, "ofis": 0.35, "sanayi": 0.80}
    )

    # Gerçek akımın pürüzsüz rastgeleliği: AR(1) log-çarpan
    AR_PHI: float = 0.95
    AR_SIGMA: float = 0.03             # eps_t = phi*eps_{t-1} + N(0, AR_SIGMA); I_true *= exp(eps)
    I_MIN: float = 0.5                 # alt kırpma (A)

    # Ölçüm örneklemesi: nominal periyot + tekdüze jitter (her okuma bağımsız)
    A_PERIOD_S: int = 60
    A_JITTER_S: int = 20               # ölçüm-A (sayaç)
    B_PERIOD_S: int = 30
    B_JITTER_S: int = 10               # ölçüm-B (izleme cihazı)

    # HETEROSKEDASTİK gürültü — PROJENİN KALBİ: sigma(I) = a + b*I
    A_NOISE_A: float = 0.30
    A_NOISE_B: float = 0.015           # ölçüm-A
    B_NOISE_A: float = 0.20
    B_NOISE_B: float = 0.010           # ölçüm-B
    # Ölçüm-B'ye sayaç-başına küçük sistematik kalibrasyon çarpanı: 1 + N(0, 0.004)
    B_CALIB_SIGMA: float = 0.004

    # Müdahale (tamper): sayaçların %3'ü (=6 sayaç), SADECE ölçüm-A az gösterir
    TAMPER_FRAC: float = 0.03
    TAMPER_BETA_CHOICES: list[float] = field(
        default_factory=lambda: [0.5, 0.6, 0.7]
    )                                  # ölçüm-A = beta * I_true (t >= t0)
    TAMPER_T0_RANGE_DAYS: tuple[float, float] = (3.0, 6.0)  # t0 ~ U(gün 3 00:00, gün 6 00:00)

    # Hizalama
    ASOF_TOLERANCE_S: int = 120        # merge_asof nearest, by=meter_id

    # Tespit
    FIXED_THRESHOLD_A: float = 5.0     # baseline: |sapma| > 5 A
    N_BINS: int = 10                   # yük kovaları: kalibrasyon dönemindeki I_B decile'ları
    Z_THRESHOLD: float = 4.0           # koşullu: |robust_z| > 4
    PERSIST_WINDOW: int = 12           # süreklilik: son 12 hizalı okumadan
    PERSIST_K: int = 8                 # en az 8'i nokta-alarm ise → kalıcı alarm
    CALIB_DAYS: int = 2                # gün 1-2 kalibrasyon (kurgu gereği temiz: t0 >= gün 3)

    K_MAX: int = 30                    # precision@k / recall@k için k = 1..30
    PLOT_SAMPLE: int = 50_000          # scatter'larda en fazla bu kadar nokta çiz (alt-örnekle)

    # Spec'te tanımsız; en basit seçenek: gün 1 = sabit bir Pazartesi.
    # Böylece gün 6-7 (Cmt-Paz) hafta sonu olur ve kalibrasyon günleri hafta içidir.
    START_DATE: str = "2025-01-06"
