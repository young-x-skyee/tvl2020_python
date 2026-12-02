from __future__ import annotations
import argparse
from pathlib import Path

from .core import compute_loudness, sone_to_phon


def main():
    parser = argparse.ArgumentParser(description="TVL time-varying loudness (Python port)")
    parser.add_argument("audio", help="Input audio file")
    parser.add_argument("--calibration-db-spl", type=float, required=True,
                        help="SPL of a full-scale sinusoid (MATLAB dBMax)")
    parser.add_argument("--filter", default="ff", choices=("ff", "df", "ed", "ed-megtubephones"),
                        help="Sound-field transfer function (default: ff; includes ed-megtubephones)")
    parser.add_argument("--output-prefix", default="tvl_result",
                        help="Prefix for result NPZ and CSV files")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--stimulus-length", type=float, required=True,
                        help="Stimulus duration in seconds; saves stimulus_length * 1000 samples")
    parser.add_argument("--no-numba", action="store_true",
                        help="Use the NumPy recurrence implementation")
    parser.add_argument("--no-progress", action="store_true",
                        help="Disable processing-stage messages and progress bars")
    args = parser.parse_args()

    result = compute_loudness(
        args.audio,
        calibration_db_spl=args.calibration_db_spl,
        filter_type=args.filter,
        batch_size=args.batch_size,
        use_numba=not args.no_numba,
        progress=not args.no_progress,
    )
    if not args.no_progress:
        print("[TVL] Saving transform arrays", flush=True)
    output_path = result.save(
        args.output_prefix,
        stimulus_length=args.stimulus_length,
    )
    peak_phon = float(sone_to_phon(result.loudness_sone))
    print(f"Peak long-term loudness: {result.loudness_sone:.3f} sone ({peak_phon:.1f} phon)")
    print(f"Frames: {result.short_term_loudness.size:,} at 1 kHz")
    print(f"Saved transforms: {output_path}")
    print(f"Transform shape: ({int(round(args.stimulus_length * 1000)):,},) per key")


if __name__ == "__main__":
    main()
