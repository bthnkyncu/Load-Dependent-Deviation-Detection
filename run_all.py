"""Tek komutla uçtan uca koşu: üret → tespit(×2) → değerlendir → 4 grafik.

NEDEN: Tezin tamamı tek bir deterministik zincirde doğrulanabilir olmalı:
`python run_all.py` her makinede aynı sayıları ve aynı grafikleri üretmeli.
Ara katman yok, önbellek yok; çıktılar outputs/ altına yazılır ve konsola
yöntem kıyas tablosu basılır.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from src.config import Config
from src.detect import (
    align,
    detect_conditional,
    detect_fixed,
    split_calib_eval,
    summarize_meters,
)
from src.evaluate import (
    build_alarms_table,
    fixed_high_load_share,
    method_metrics,
    print_summary_table,
)
from src.generate import generate
from src.plots import make_all_plots


def main() -> None:
    """Uçtan uca koşu; outputs/ klasörünü doldurur."""
    t_start = time.time()
    cfg = Config()
    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    print(f"[1/4] Veri üretiliyor… {cfg.N_METERS} sayaç × {cfg.DAYS} gün")
    df_a, df_b, meters = generate(cfg)
    meters.to_csv(out_dir / "ground_truth.csv", index=False)

    print(f"[2/4] Hizalama ve tespit… (A: {len(df_a):,} okuma, B: {len(df_b):,} okuma)")
    aligned = align(df_a, df_b, cfg)
    calib, evaluation = split_calib_eval(aligned, cfg)
    detected_fixed = detect_fixed(evaluation, cfg)
    detected_cond, _edges, stats = detect_conditional(calib, evaluation, cfg)
    summary_fixed = summarize_meters(detected_fixed, meters, cfg)
    summary_cond = summarize_meters(detected_cond, meters, cfg)

    print("[3/4] Değerlendirme…")
    metrics = {
        "fixed": method_metrics(summary_fixed, meters, cfg),
        "conditional": method_metrics(summary_cond, meters, cfg),
        "diagnostic": fixed_high_load_share(detected_fixed, meters),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    alarms = build_alarms_table(
        {"fixed": summary_fixed, "conditional": summary_cond}, meters
    )
    alarms.to_csv(out_dir / "alarms.csv", index=False)

    print("[4/4] Grafikler çiziliyor…")
    make_all_plots(
        aligned, evaluation, detected_cond, stats, meters, summary_cond, metrics, cfg, out_dir
    )

    print_summary_table(metrics)
    print(f"\nGrafikler ve çıktılar outputs/ altında. Toplam süre: {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
