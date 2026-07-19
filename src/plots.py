"""4 grafik: tezin görsel kanıtları (matplotlib, varsayılan stil).

NEDEN: Sayısal metrikler "ne kadar" sorusunu, grafikler "neden" sorusunu
yanıtlar. Fig1 sabit eşiğin yapısal hatasını tek bakışta gösterir: gürültü
bulutu yükle genişlerken eşik düz bir çizgidir — sağda taşar (yanlış alarm),
solda müdahaleyi örter (kaçırma). Fig2 koşullu bandın yükle birlikte
genişleyerek her iki hatayı da nasıl kapattığını gösterir. Fig3 iki yöntemin
sıralama kalitesini (P@k / R@k) kıyaslar; Fig4 tek bir müdahaleli sayaçta
alarmın zaman içindeki doğuşunu anlatır.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import Config

GRAY = "0.55"
RED = "tab:red"


def _tamper_active_mask(df: pd.DataFrame, meters: pd.DataFrame) -> pd.Series:
    """Satır bazında 'müdahale etkin' bayrağı: sayaç müdahaleli VE ts >= t0."""
    merged = df.merge(meters[["meter_id", "is_tampered", "t0"]], on="meter_id", how="left")
    mask = merged["is_tampered"].fillna(False) & (merged["ts"] >= merged["t0"])
    return pd.Series(mask.to_numpy(), index=df.index)


def _subsample(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Scatter için seed'li rastgele alt-örnek (en fazla PLOT_SAMPLE satır)."""
    if len(df) <= cfg.PLOT_SAMPLE:
        return df
    rng = np.random.default_rng(cfg.SEED)
    idx = rng.choice(len(df), size=cfg.PLOT_SAMPLE, replace=False)
    return df.iloc[np.sort(idx)]


def _scatter_deviation(ax: plt.Axes, df: pd.DataFrame, tamper_active: pd.Series) -> None:
    """Ortak scatter: temiz gri, müdahale-etkin kırmızı (üstte)."""
    clean = df[~tamper_active]
    red = df[tamper_active]
    ax.scatter(clean["i_b"], clean["sapma"], s=4, c=GRAY, alpha=0.15, linewidths=0, label="temiz")
    ax.scatter(red["i_b"], red["sapma"], s=4, c=RED, alpha=0.15, linewidths=0, label="müdahaleli (t ≥ t0)")
    ax.set_xlabel("Yük — ölçüm-B (A)")
    ax.set_ylabel("Sapma (A)")
    leg = ax.legend(loc="upper left")
    for handle in leg.legend_handles:
        handle.set_alpha(1.0)


def fig1_fixed_threshold(evaluation: pd.DataFrame, meters: pd.DataFrame, cfg: Config, out_dir: Path) -> None:
    """Sabit eşik grafiği: ±5 A çizgileri yüke aldırmaz."""
    df = _subsample(evaluation, cfg)
    tamper_active = _tamper_active_mask(df, meters)
    fig, ax = plt.subplots(figsize=(9, 6))
    _scatter_deviation(ax, df, tamper_active)
    thr = cfg.FIXED_THRESHOLD_A
    ax.axhline(thr, color="k", lw=1.2, ls="--")
    ax.axhline(-thr, color="k", lw=1.2, ls="--", label=f"±{thr:g} A sabit eşik")
    ax.set_title("Sabit eşik: yüksek yükte yanlış alarm, düşük yükte kaçırma")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_fixed_threshold.png", dpi=150)
    plt.close(fig)


def fig2_conditional_threshold(
    evaluation: pd.DataFrame,
    meters: pd.DataFrame,
    stats: pd.DataFrame,
    cfg: Config,
    out_dir: Path,
) -> None:
    """Koşullu eşik grafiği: med ± Z*1.4826*MAD bandı yükle genişler."""
    df = _subsample(evaluation, cfg)
    tamper_active = _tamper_active_mask(df, meters)
    fig, ax = plt.subplots(figsize=(9, 6))
    _scatter_deviation(ax, df, tamper_active)
    half_width = cfg.Z_THRESHOLD * 1.4826 * stats["mad"]
    lo = stats["med"] - half_width
    hi = stats["med"] + half_width
    ax.plot(stats["center"], stats["med"], color="k", lw=1.0, label="kova medyanı")
    ax.plot(stats["center"], hi, color="tab:blue", lw=1.4)
    ax.plot(stats["center"], lo, color="tab:blue", lw=1.4, label=f"med ± {cfg.Z_THRESHOLD:g}·1.4826·MAD")
    ax.fill_between(stats["center"], lo, hi, color="tab:blue", alpha=0.10)
    ax.legend(loc="upper left")
    ax.set_title("Yüke-koşullu eşik: bant yükle genişler, düşük yükte daralır")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_conditional_threshold.png", dpi=150)
    plt.close(fig)


def fig3_precision_at_k(metrics: dict, cfg: Config, out_dir: Path) -> None:
    """P@k (kalın) ve R@k (ince kesikli), iki yöntem; k=6 referans çizgisi."""
    ks = np.arange(1, cfg.K_MAX + 1)
    fig, ax = plt.subplots(figsize=(9, 6))
    styles = {"fixed": ("tab:orange", "sabit-eşik"), "conditional": ("tab:blue", "koşullu-z")}
    for method, (color, name) in styles.items():
        m = metrics[method]
        ax.plot(ks, m["precision_at_k"], color=color, lw=2.4, label=f"{name} — precision@k")
        ax.plot(ks, m["recall_at_k"], color=color, lw=1.2, ls="--", label=f"{name} — recall@k")
    n_pos = metrics["conditional"]["n_tampered"]
    ax.axvline(n_pos, color="0.3", lw=1.0, ls=":", label=f"k={n_pos} (gerçek pozitif sayısı)")
    ax.set_xlabel("k (incelenen sayaç sayısı)")
    ax.set_ylabel("precision@k / recall@k")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(1, cfg.K_MAX)
    ax.legend(loc="center right")
    ax.set_title("Sıralama kalitesi: precision@k ve recall@k")
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_precision_at_k.png", dpi=150)
    plt.close(fig)


def _true_segments(ts: pd.Series, flag: np.ndarray) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Ardışık True bölgelerinin (başlangıç, bitiş) zaman aralıkları."""
    segments: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    start_ts: pd.Timestamp | None = None
    ts_values = ts.to_numpy()
    for i, active in enumerate(flag):
        if active and start_ts is None:
            start_ts = ts_values[i]
        elif not active and start_ts is not None:
            segments.append((start_ts, ts_values[i - 1]))
            start_ts = None
    if start_ts is not None:
        segments.append((start_ts, ts_values[-1]))
    return segments


def fig4_example_meter(
    aligned: pd.DataFrame,
    detected_cond: pd.DataFrame,
    meters: pd.DataFrame,
    summary_cond: pd.DataFrame,
    cfg: Config,
    out_dir: Path,
) -> None:
    """Bir müdahaleli sayaç: üstte i_a/i_b + t0; altta z + eşik + kalıcı-alarm."""
    tampered = meters[meters["is_tampered"]].merge(
        summary_cond[["meter_id", "first_alarm_ts"]], on="meter_id"
    )
    detected = tampered[tampered["first_alarm_ts"].notna()].sort_values("meter_id")
    row = (detected if len(detected) else tampered).iloc[0]
    meter_id = row["meter_id"]
    delay_h = (
        (row["first_alarm_ts"] - row["t0"]).total_seconds() / 3600.0
        if pd.notna(row["first_alarm_ts"])
        else None
    )

    series = aligned[aligned["meter_id"] == meter_id]
    cond = detected_cond[detected_cond["meter_id"] == meter_id]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax1.plot(series["ts"], series["i_a"], lw=0.7, color="tab:orange", label="ölçüm-A (sayaç)")
    ax1.plot(series["ts"], series["i_b"], lw=0.7, color="tab:blue", alpha=0.8, label="ölçüm-B (izleme)")
    ax1.axvline(row["t0"], color=RED, lw=1.4, ls="--", label="t0 (müdahale başlangıcı)")
    ax1.set_ylabel("Akım (A)")
    ax1.legend(loc="upper left")

    ax2.plot(cond["ts"], cond["z"], lw=0.7, color="tab:blue", label="robust-z")
    ax2.axhline(cfg.Z_THRESHOLD, color="k", lw=1.0, ls="--")
    ax2.axhline(-cfg.Z_THRESHOLD, color="k", lw=1.0, ls="--", label=f"±{cfg.Z_THRESHOLD:g} eşik")
    ax2.axvline(row["t0"], color=RED, lw=1.4, ls="--")
    for seg_start, seg_end in _true_segments(cond["ts"], cond["persist_alarm"].to_numpy()):
        ax2.axvspan(seg_start, seg_end, color=RED, alpha=0.15)
    ax2.set_ylabel("Robust-z")
    ax2.set_xlabel("Zaman")
    ax2.legend(loc="lower left")

    delay_txt = f"{delay_h:.1f} sa" if delay_h is not None else "tespit yok"
    fig.suptitle(f"Örnek müdahaleli sayaç {meter_id} — beta={row['beta']:g}, gecikme={delay_txt}")
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_example_meter.png", dpi=150)
    plt.close(fig)


def make_all_plots(
    aligned: pd.DataFrame,
    evaluation: pd.DataFrame,
    detected_cond: pd.DataFrame,
    stats: pd.DataFrame,
    meters: pd.DataFrame,
    summary_cond: pd.DataFrame,
    metrics: dict,
    cfg: Config,
    out_dir: Path,
) -> None:
    """4 grafiği outputs/ altına üretir."""
    fig1_fixed_threshold(evaluation, meters, cfg, out_dir)
    fig2_conditional_threshold(evaluation, meters, stats, cfg, out_dir)
    fig3_precision_at_k(metrics, cfg, out_dir)
    fig4_example_meter(aligned, detected_cond, meters, summary_cond, cfg, out_dir)
