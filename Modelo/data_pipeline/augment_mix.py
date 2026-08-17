"""
Etapa C - Augmentation: genera clips sinteticos de "Eating_aireation" mezclando
aditivamente clips reales de Eating con clips reales de Repose_aireation (ruido
de aireador sin actividad de alimentacion), a distintos niveles de "intensidad
de aireacion" y con variacion aleatoria (offset temporal, ganancia).

Justificacion empirica: se valido que sumar Eating + k*Repose_aireation (con k
elegido para igualar la energia en banda AIREADOR_BAND_HZ observada en clips
reales de Eating_aireation) reproduce el PSD real dentro de ~1-3 dB. No es una
sustitucion perfecta de datos reales (ver README/recomendacion), se recomienda
usar esto como bootstrap y validar/calibrar con un set real.

Uso (desde la raiz del repo):
    python data_pipeline/augment_mix.py --n-per-hydrophone 200
"""
import os
import sys
import csv
import random
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np
from scipy import signal

from config import (
    ROOT_DIR, CLASS_EATING, CLASS_REPOSE_AIREATION, SYNTH_OUTPUT_DIR,
    AIREADOR_BAND_HZ, SYNTH_BAND_ELEVATION_DB_RANGE, SYNTH_EATING_GAIN_JITTER_DB,
    SYNTH_VARIANTS_PER_PAIR, RANDOM_SEED, TARGET_SR,
)
from audio_io import load_wav, save_wav, list_class_wavs, group_by_hydrophone


def band_power(x, sr, lo, hi, nperseg=4096):
    nperseg = min(nperseg, len(x))
    f, pxx = signal.welch(x, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    mask = (f >= lo) & (f < hi)
    return float(np.sum(pxx[mask]))


def fit_noise_scale_for_elevation_db(eating, noise, sr, band, elevation_db):
    """Calcula el factor k tal que sumar k*noise a `eating` eleva la energia en
    `band` en aproximadamente `elevation_db` respecto al piso propio de `eating`."""
    eating_bp = band_power(eating, sr, *band)
    noise_bp = band_power(noise, sr, *band)
    if noise_bp <= 0:
        return 0.0
    target_bp = eating_bp * (10 ** (elevation_db / 10.0))
    needed_noise_power = max(target_bp - eating_bp, 0.0)
    k = np.sqrt(needed_noise_power / noise_bp)
    return float(k)


def fit_noise_segment(noise, n_target, rng):
    """Recorta o repite (tiling) el clip de ruido para que tenga largo n_target,
    con un offset aleatorio para variar la fase de la mezcla."""
    if len(noise) >= n_target:
        max_start = len(noise) - n_target
        start = rng.randint(0, max_start) if max_start > 0 else 0
        return noise[start:start + n_target]
    # ruido mas corto que el clip de eating -> tile con offset aleatorio
    reps = int(np.ceil(n_target / len(noise))) + 1
    tiled = np.tile(noise, reps)
    start = rng.randint(0, len(noise) - 1)
    return tiled[start:start + n_target]


def normalize_headroom(x, peak_target=0.98):
    peak = np.max(np.abs(x))
    if peak > peak_target:
        x = x * (peak_target / peak)
    return x


def mix_one(eating_path, noise_path, sr, rng):
    eating, sr_e = load_wav(eating_path)
    noise, sr_n = load_wav(noise_path)
    assert sr_e == sr_n == sr, (
        f"sample rate mismatch: {eating_path}={sr_e}, {noise_path}={sr_n}, esperado {sr}. "
        "Agrega resampleo si tu dataset tiene tasas mixtas."
    )

    eating = eating - np.mean(eating)
    noise = noise - np.mean(noise)

    gain_db = rng.uniform(*SYNTH_EATING_GAIN_JITTER_DB)
    eating = eating * (10 ** (gain_db / 20.0))

    elevation_db = rng.uniform(*SYNTH_BAND_ELEVATION_DB_RANGE)
    k = fit_noise_scale_for_elevation_db(eating, noise, sr, AIREADOR_BAND_HZ, elevation_db)

    noise_seg = fit_noise_segment(noise, len(eating), rng)
    mixed = eating + k * noise_seg
    mixed = normalize_headroom(mixed)

    meta = {
        "eating_gain_db": round(gain_db, 2),
        "target_elevation_db": round(elevation_db, 2),
        "noise_scale_k": round(k, 4),
    }
    return mixed, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-hydrophone", type=int, default=None,
                     help="numero de clips sinteticos a generar por hidrofono "
                          "(default: len(eating)*len(noise)*SYNTH_VARIANTS_PER_PAIR, todas las combinaciones)")
    ap.add_argument("--out", default=SYNTH_OUTPUT_DIR)
    args = ap.parse_args()

    rng = random.Random(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    eating_paths = list_class_wavs(ROOT_DIR, CLASS_EATING)
    noise_paths = list_class_wavs(ROOT_DIR, CLASS_REPOSE_AIREATION)
    if not eating_paths or not noise_paths:
        raise SystemExit(
            f"No se encontraron wavs. Eating={len(eating_paths)} Repose_aireation={len(noise_paths)}. "
            "Revisa ROOT_DIR en config.py"
        )

    eating_by_hid = group_by_hydrophone(eating_paths)
    noise_by_hid = group_by_hydrophone(noise_paths)

    os.makedirs(args.out, exist_ok=True)
    manifest_path = os.path.join(args.out, "manifest.csv")
    rows = []
    total = 0

    common_hids = sorted(set(eating_by_hid) & set(noise_by_hid))
    missing = sorted(set(eating_by_hid) ^ set(noise_by_hid))
    if missing:
        print(f"[aviso] hidrofonos sin pareja Eating/Repose_aireation, se omiten: {missing}")

    # --- progreso: precalcular cuantos clips se van a generar en total ---
    variants = SYNTH_VARIANTS_PER_PAIR
    total_expected = 0
    for hid in common_hids:
        n_pairs = len(eating_by_hid[hid]) * len(noise_by_hid[hid])
        target = args.n_per_hydrophone if args.n_per_hydrophone is not None else n_pairs * variants
        total_expected += min(target, n_pairs * variants) if args.n_per_hydrophone is None else target
    print(f"Total de clips sinteticos a generar: {total_expected}\n")
    progress_step = max(1, total_expected // 100)  # imprime ~100 veces en toda la corrida

    for hid in common_hids:
        e_list = eating_by_hid[hid]
        n_list = noise_by_hid[hid]
        pairs = [(e, n) for e in e_list for n in n_list]
        rng.shuffle(pairs)

        if args.n_per_hydrophone is not None:
            needed_pairs = max(1, -(-args.n_per_hydrophone // variants))  # ceil div
            pairs = (pairs * (needed_pairs // len(pairs) + 1))[:needed_pairs]

        count_this_hid = 0
        for e_path, n_path in pairs:
            for v in range(variants):
                if args.n_per_hydrophone is not None and count_this_hid >= args.n_per_hydrophone:
                    break
                try:
                    mixed, meta = mix_one(e_path, n_path, TARGET_SR, rng)
                except (RuntimeError, AssertionError) as ex:
                    # e_path o n_path corrupto/vacio, o con sample rate inesperado
                    # -- se salta esta combinacion especifica sin tumbar el resto
                    print(f"[aviso] saltando combinacion (archivo danado o sr distinto): {ex}")
                    continue

                out_name = f"synth_hid{hid}_{os.path.splitext(os.path.basename(e_path))[0]}__" \
                           f"{os.path.splitext(os.path.basename(n_path))[0]}__v{v}.wav"
                out_path = os.path.join(args.out, hid, out_name)
                save_wav(out_path, mixed, TARGET_SR)

                row = {"file": out_path, "hydrophone": hid, "source_eating": e_path,
                       "source_noise": n_path, **meta}
                rows.append(row)
                count_this_hid += 1
                total += 1
                if total % progress_step == 0 or total == total_expected:
                    pct = 100 * total / total_expected
                    print(f"  [{total}/{total_expected}] {pct:.1f}%")
            if args.n_per_hydrophone is not None and count_this_hid >= args.n_per_hydrophone:
                break

        print(f"hidrofono {hid}: {count_this_hid} clips sinteticos generados")

    with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nTotal generado: {total} clips")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
