"""Python implementation of the TVL / tv2018 time-varying loudness model.

The algorithm follows the MATLAB implementation bundled with the Kymata
Function Sandbox archive:
  auditory/TVL_2020/ISO_532-3/tv2018.m
  auditory/TVL_2020/ISO_532-3/TVL 2018/tv2018/*.m

The MATLAB implementation identifies the model as based on Moore, Glasberg &
Schlittenlacher (2016), with time-varying processing derived from Glasberg &
Moore (2002) and binaural stationary loudness from Moore & Glasberg (2007).

This port preserves the numerical model and replaces the frame-wise MATLAB
FFT/matrix work with batched NumPy/SciPy operations. It intentionally fixes an
apparent stereo-handling bug in tv2018.m (``s = s(:)`` flattens stereo input).
Set ``matlab_legacy_flatten=True`` to reproduce that behaviour when needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Union
import math
import sys

import numpy as np
from scipy import fft, signal, ndimage
from scipy.interpolate import PchipInterpolator
from scipy.io import loadmat, wavfile
from scipy.special import i0

try:  # Optional acceleration for the sequential attack/release recurrences.
    from numba import njit, prange
except Exception:  # pragma: no cover - environment-dependent optional dependency
    njit = None
    prange = range


ArrayLike = Union[np.ndarray, list, tuple]
_DATA_DIR = Path(__file__).resolve().parent / "data"
_FILTERS_FILE = _DATA_DIR / "transfer_functions_32000.npz"
_SONE_PHON_FILE = _DATA_DIR / "sone_phon_table.npz"
_FS_MODEL = 32_000
_N_FFT = 2_048
_HOP = 32
_N_ERB = 150
_ERB_CENTRES = 1.75 + 0.25 * np.arange(_N_ERB, dtype=np.float64)


def _progress_iter(iterable, *, enabled: bool, total: int, description: str, unit: str):
    """Return a progress-aware iterator with sensible terminal/log behaviour.

    In an interactive terminal this uses tqdm's live progress bar. When stderr
    is redirected (for example, by Slurm), it emits occasional percentage
    updates instead of carriage-return progress-bar output.
    """
    if not enabled:
        return iterable

    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover - tqdm is a declared dependency
        print(f"[TVL] {description} ({total:,} {unit})", file=sys.stderr, flush=True)
        return iterable

    if sys.stderr.isatty():
        return tqdm(
            iterable,
            total=total,
            desc=description,
            unit=unit,
            dynamic_ncols=True,
            mininterval=0.5,
        )

    def _logged_iterator():
        report_every = max(1, total // 20)
        for index, item in enumerate(iterable, start=1):
            if index == 1 or index % report_every == 0 or index == total:
                percentage = 100.0 * index / max(total, 1)
                print(
                    f"[TVL] {description}: {percentage:5.1f}% "
                    f"({index:,}/{total:,} {unit})",
                    file=sys.stderr,
                    flush=True,
                )
            yield item

    return _logged_iterator()


def _status(message: str, enabled: bool) -> None:
    """Print a concise processing-stage message when progress is enabled."""
    if enabled:
        print(f"[TVL] {message}", file=sys.stderr, flush=True)


@dataclass
class TVLResult:
    """Outputs of the time-varying loudness calculation.

    Time-series arrays are sampled at 1 kHz. Specific-loudness matrices have
    shape ``(n_time_points, 150)`` and follow ERB-rate centres 1.75:0.25:39.
    Loudness values are in sones.
    """

    loudness_sone: float
    short_term_loudness: np.ndarray
    long_term_loudness: np.ndarray
    instantaneous_loudness_left: np.ndarray
    instantaneous_loudness_right: np.ndarray
    short_term_loudness_left: np.ndarray
    short_term_loudness_right: np.ndarray
    long_term_loudness_left: np.ndarray
    long_term_loudness_right: np.ndarray
    instantaneous_specific_loudness_left: np.ndarray
    instantaneous_specific_loudness_right: np.ndarray
    short_term_specific_loudness_left: np.ndarray
    short_term_specific_loudness_right: np.ndarray
    sample_rate: int = 1_000

    @property
    def time_ms(self) -> np.ndarray:
        """Time in milliseconds, starting at zero."""
        return np.arange(self.short_term_loudness.size, dtype=np.int64)

    def as_legacy_tuple(self):
        """Return the five outputs in the order used by MATLAB ``tv2018.m``."""
        return (
            self.loudness_sone,
            self.short_term_loudness,
            self.long_term_loudness,
            self.instantaneous_loudness_left,
            self.instantaneous_loudness_right,
        )

    def save(
        self,
        output_path: Union[str, Path],
        *,
        stimulus_length: float,
    ) -> Path:
        """Save the ``save_as_mat4.m`` transforms as flat 1-D arrays.

        The archive contains exactly ``IL``, ``IL1``-``IL9`` and ``STL``.
        ``stimulus_length`` is specified in seconds. Since the model outputs
        one frame per millisecond, each saved transform contains exactly
        ``round(stimulus_length * 1000)`` samples and has shape ``(n_samples,)``.

        ``IL`` is left-channel instantaneous loudness, ``STL`` is left-channel
        short-term loudness, and ``IL1``-``IL9`` are sums of the left-channel
        instantaneous specific loudness over the nine ERB-bin ranges used in
        ``save_as_mat4.m``. The ranges deliberately share their boundary bins,
        matching MATLAB's inclusive indexing (1:16, 16:32, ...).

        Parameters
        ----------
        output_path:
            Output filename or prefix. Its suffix is replaced with ``.npz``.
        stimulus_length:
            Stimulus duration in seconds. For example, ``403`` saves 403,000
            samples from each transform.

        Returns
        -------
        pathlib.Path
            Path to the compressed NPZ file. Its only keys are ``IL``,
            ``IL1``-``IL9`` and ``STL``; all values are flat 1-D arrays.
        """
        try:
            stimulus_length = float(stimulus_length)
        except (TypeError, ValueError) as exc:
            raise TypeError("stimulus_length must be a positive number of seconds.") from exc
        if not math.isfinite(stimulus_length) or stimulus_length <= 0:
            raise ValueError("stimulus_length must be finite and greater than zero.")

        # The loudness time series is sampled at 1 kHz. Require the requested
        # duration to resolve to an integer number of milliseconds.
        exact_samples = stimulus_length * self.sample_rate
        n_samples = int(round(exact_samples))
        if not math.isclose(exact_samples, n_samples, rel_tol=0.0, abs_tol=1e-7):
            raise ValueError(
                "stimulus_length must be representable to millisecond precision "
                "because the transforms are sampled at 1 kHz."
            )

        n_available = int(self.short_term_loudness_left.size)
        if n_available < n_samples:
            raise ValueError(
                f"Cannot save {stimulus_length:g} seconds ({n_samples:,} samples): "
                f"the result contains only {n_available:,} frames."
            )

        def _flat_time_series(values: np.ndarray) -> np.ndarray:
            values = np.asarray(values)
            if values.ndim != 1:
                raise ValueError(
                    f"Expected a 1-D time series when saving transforms; got {values.shape}."
                )
            if values.size < n_samples:
                raise ValueError(
                    f"Transform source contains only {values.size:,} frames, "
                    f"but {n_samples:,} are required."
                )
            return np.asarray(values[:n_samples], dtype=np.float64)

        specific = np.asarray(self.instantaneous_specific_loudness_left)
        if specific.ndim != 2 or specific.shape[1] != 150:
            raise ValueError(
                "instantaneous_specific_loudness_left must have shape "
                f"(n_frames, 150); received {specific.shape}."
            )
        if specific.shape[0] < n_samples:
            raise ValueError(
                "instantaneous_specific_loudness_left contains only "
                f"{specific.shape[0]:,} frames, but {n_samples:,} are required."
            )

        transforms = {
            "IL": _flat_time_series(self.instantaneous_loudness_left),
        }
        # MATLAB's inclusive ranges are 1:16, 16:32, ..., 128:150.
        # Convert to zero-based, half-open slices while preserving each shared
        # one-bin boundary between adjacent ranges.
        for band in range(1, 10):
            start = 0 if band == 1 else (band - 1) * 16 - 1
            stop = 150 if band == 9 else band * 16
            band_sum = np.sum(specific[:n_samples, start:stop], axis=1)
            transforms[f"IL{band}"] = _flat_time_series(band_sum)
        transforms["STL"] = _flat_time_series(self.short_term_loudness_left)

        path = Path(output_path).with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **transforms)
        return path

    def save_full(self, output_prefix: Union[str, Path]) -> tuple[Path, Path]:
        """Save every raw result array to NPZ plus a per-ear time-series CSV.

        This is an optional diagnostic export. For the compact transform file
        used by downstream Kymata code, use :meth:`save` instead.
        """
        prefix = Path(output_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        npz_path = prefix.with_suffix(".npz")
        csv_path = prefix.with_name(prefix.name + "_loudness.csv")
        np.savez_compressed(
            npz_path,
            loudness_sone=np.asarray(self.loudness_sone),
            time_ms=self.time_ms,
            short_term_loudness=self.short_term_loudness,
            long_term_loudness=self.long_term_loudness,
            instantaneous_loudness_left=self.instantaneous_loudness_left,
            instantaneous_loudness_right=self.instantaneous_loudness_right,
            short_term_loudness_left=self.short_term_loudness_left,
            short_term_loudness_right=self.short_term_loudness_right,
            long_term_loudness_left=self.long_term_loudness_left,
            long_term_loudness_right=self.long_term_loudness_right,
            instantaneous_specific_loudness_left=self.instantaneous_specific_loudness_left,
            instantaneous_specific_loudness_right=self.instantaneous_specific_loudness_right,
            short_term_specific_loudness_left=self.short_term_specific_loudness_left,
            short_term_specific_loudness_right=self.short_term_specific_loudness_right,
        )
        table = np.column_stack(
            [
                self.time_ms,
                self.instantaneous_loudness_left,
                self.instantaneous_loudness_right,
                self.short_term_loudness_left,
                self.short_term_loudness_right,
                self.short_term_loudness,
                self.long_term_loudness_left,
                self.long_term_loudness_right,
                self.long_term_loudness,
            ]
        )
        np.savetxt(
            csv_path,
            table,
            delimiter=",",
            header=(
                "time_ms,instantaneous_left_sone,instantaneous_right_sone,"
                "short_term_left_sone,short_term_right_sone,short_term_total_sone,"
                "long_term_left_sone,long_term_right_sone,long_term_total_sone"
            ),
            comments="",
            fmt="%.8g",
        )
        return npz_path, csv_path


def sone_to_phon(sone: ArrayLike) -> np.ndarray:
    """Convert sone to phon using the table bundled with the MATLAB code."""
    with np.load(_SONE_PHON_FILE) as table:
        fn = PchipInterpolator(table["sone"], table["phon"], extrapolate=False)
        return np.asarray(fn(np.asarray(sone, dtype=np.float64)))


def phon_to_sone(phon: ArrayLike) -> np.ndarray:
    """Convert phon to sone using the table bundled with the MATLAB code."""
    with np.load(_SONE_PHON_FILE) as table:
        fn = PchipInterpolator(table["phon"], table["sone"], extrapolate=False)
        return np.asarray(fn(np.asarray(phon, dtype=np.float64)))


def _load_audio(audio: Union[str, Path, ArrayLike], sample_rate: int | None):
    if isinstance(audio, (str, Path)):
        try:
            import soundfile as sf
            x, fs = sf.read(str(audio), dtype="float64", always_2d=True)
        except ImportError:  # pragma: no cover - soundfile normally installed
            fs, raw = wavfile.read(str(audio))
            raw_dtype = np.asarray(raw).dtype
            x = np.asarray(raw, dtype=np.float64)
            if np.issubdtype(raw_dtype, np.integer):
                info = np.iinfo(raw_dtype)
                x /= float(max(abs(info.min), info.max))
            if x.ndim == 1:
                x = x[:, None]
        if sample_rate is not None and int(sample_rate) != int(fs):
            raise ValueError(
                f"sample_rate={sample_rate} conflicts with file sample rate {fs}."
            )
        sample_rate = int(fs)
    else:
        if sample_rate is None:
            raise ValueError("sample_rate is required when audio is an array.")
        raw = np.asarray(audio)
        if np.issubdtype(raw.dtype, np.integer):
            info = np.iinfo(raw.dtype)
            x = raw.astype(np.float64)
            if np.issubdtype(raw.dtype, np.unsignedinteger):
                midpoint = (info.max + 1.0) / 2.0
                x = (x - midpoint) / midpoint
            else:
                x /= float(max(abs(info.min), info.max))
        else:
            x = np.asarray(raw, dtype=np.float64)
        sample_rate = int(sample_rate)
        if sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer in Hz.")

    if x.ndim == 1:
        x = x[:, None]
    elif x.ndim == 2 and x.shape[0] <= 8 and x.shape[1] > 8:
        # Accept channel-first arrays (e.g. 2 x n_samples) as a convenience.
        x = x.T
    if x.ndim != 2 or x.shape[1] not in (1, 2):
        raise ValueError(
            "audio must be mono or stereo with shape (n_samples,) or "
            "(n_samples, 1/2). Multichannel audio is not supported."
        )
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    if sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer in Hz.")
    if x.shape[0] == 0:
        raise ValueError("audio contains no samples.")
    if not np.all(np.isfinite(x)):
        raise ValueError("audio contains NaN or infinite samples.")
    return np.ascontiguousarray(x, dtype=np.float64), sample_rate


def _matlab_round_positive(x: float) -> int:
    """MATLAB round for the positive quantities used in filter design."""
    return int(math.floor(x + 0.5))


def _calculate_resampling_filter(fs_out: int, fs_in: int):
    """Port of CalculateFilterImpulseResponse.m."""
    ratio = Fraction(int(fs_out), int(fs_in))
    up, down = ratio.numerator, ratio.denominator
    downsampling = down > up
    wanted_order = 32

    if downsampling:
        dtg = down / 0.93
        adapted_order = int(math.ceil(wanted_order * dtg / up))
    else:
        dtg = up
        adapted_order = wanted_order

    impulse_size = int(math.floor(adapted_order * up / 2.0) * 2 + 1)
    d_len = wanted_order * dtg
    length = int(math.floor(d_len)) + 1
    if length % 2 == 0:
        d_len = _matlab_round_positive(d_len / 2.0) * 2
        length = int(d_len) + 1

    dx = -0.5 * math.floor(d_len)
    beta_max, beta_min, delta_f_max = 8.96, 6.75, 0.07
    beta = beta_max
    delta_f = (
        down * (beta / 0.1102 + 0.7)
        / (2.0 * math.pi * 2.285 * (length - 1))
    )
    if delta_f > delta_f_max:
        beta = (
            (2.285 * (length - 1) * 2.0 * math.pi * delta_f_max - 0.7)
            * 0.1102
            / down
        )
    beta = max(beta, beta_min)

    n = np.arange(length, dtype=np.float64)
    x_sinc = math.pi / dtg * (dx + n)
    sinc_values = np.ones_like(x_sinc)
    nz = x_sinc != 0.0
    sinc_values[nz] = np.sin(x_sinc[nz]) / x_sinc[nz]
    window_arg = np.linspace(-1.0, 1.0, length)
    kaiser = i0(beta * np.sqrt(np.maximum(0.0, 1.0 - window_arg**2))) / i0(beta)

    impulse = np.zeros(impulse_size, dtype=np.float64)
    impulse[:length] = sinc_values * kaiser
    coeff_sum = impulse.sum()
    if coeff_sum != 0.0:
        impulse *= up / coeff_sum
    time_zero = (length - 1) / 2.0
    return impulse, up, down, time_zero


def _sort_resampling_coefficients(impulse, up: int, down: int, time_zero: float):
    """Port of sortFilterCoeffs.m; creates one FIR row per polyphase."""
    length = (impulse.size - 1) / up
    impulse = np.asarray(impulse, dtype=np.float64)
    if (impulse.size - 1) / 2 == time_zero:
        length += 1
        impulse = np.concatenate([impulse, np.zeros(up - 1, dtype=np.float64)])
    elif length == round(length):
        impulse = impulse[:-1]
    else:
        length = _matlab_round_positive(length)

    if length != round(length):
        raise RuntimeError("Resampling filter length is not an integer.")
    length = int(length)
    coeffs = np.empty((up, length), dtype=np.float64)
    for phase in range(up):
        idx_up = phase * down + time_zero
        idx_s = math.floor(idx_up / up)
        diff = int(idx_up - idx_s * up)
        row = impulse[diff::up][::-1]
        if row.size != length:
            raise RuntimeError(
                f"Unexpected polyphase row length {row.size}; expected {length}."
            )
        coeffs[phase] = row
    return coeffs


def _resample_to_32k(
    x: np.ndarray,
    fs_in: int,
    chunk_size: int = 8192,
    *,
    progress: bool = False,
):
    """Exact polyphase-style port of the bundled MATLAB resampler."""
    if fs_in == _FS_MODEL:
        return x
    impulse, up, down, time_zero = _calculate_resampling_filter(_FS_MODEL, fs_in)
    coeffs = _sort_resampling_coefficients(impulse, up, down, time_zero)
    delay = coeffs.shape[1] // 2
    len_s = coeffs.shape[1] - 1
    # The supplied MATLAB routine pads by ``delay``. For genuine upsampling,
    # its first polyphase window can extend farther left than that and would
    # index before the array. Extend the constant-edge padding only as much as
    # needed to make that same FIR window well-defined.
    pad_length = max(delay, len_s - math.floor(time_zero / up))

    # MATLAB repeats the first and last sample in the FIR delay line.
    padded = np.concatenate(
        [
            np.repeat(x[:1], pad_length, axis=0),
            x,
            np.repeat(x[-1:], pad_length, axis=0),
        ],
        axis=0,
    )
    n_out = (x.shape[0] * up) // down
    out = np.empty((n_out, x.shape[1]), dtype=np.float64)
    tap_offsets = np.arange(len_s + 1, dtype=np.int64)

    starts = range(0, n_out, chunk_size)
    n_chunks = (n_out + chunk_size - 1) // chunk_size
    for start in _progress_iter(
        starts,
        enabled=progress,
        total=n_chunks,
        description="Resampling to 32 kHz",
        unit="chunk",
    ):
        stop = min(start + chunk_size, n_out)
        out_index = np.arange(start, stop, dtype=np.int64)
        idx_up = out_index * down + time_zero
        idx_s = np.floor(idx_up / up).astype(np.int64)
        sample_start = idx_s + pad_length - len_s
        sample_idx = sample_start[:, None] + tap_offsets[None, :]
        phase = out_index % up
        gathered = padded[sample_idx]  # (n_chunk, taps, channels)
        out[start:stop] = np.einsum(
            "bt,btc->bc", coeffs[phase], gathered, optimize=True
        )
    return out


def _load_filter(filter_type: Union[str, Path, np.ndarray]):
    """Load one of the bundled 32 kHz transfer filters or explicit coefficients.

    ``ed-megtubephones`` is a 4097-tap symmetric, linear-phase FIR supplied
    separately as ``data/ed_MEGtubephones_32000.mat``. The original ff/df/ed
    filters remain the 2049-tap filters stored in the NPZ file.
    """
    if isinstance(filter_type, np.ndarray):
        coeffs = np.asarray(filter_type, dtype=np.float64).ravel()
    else:
        name = Path(str(filter_type)).name.lower()
        key = name.replace("_32000.mat", "").replace("_32000", "").replace(".mat", "")
        key = key.replace("-", "_")
        if key in {"ff", "df", "ed"}:
            with np.load(_FILTERS_FILE) as data:
                coeffs = np.asarray(data[key], dtype=np.float64).ravel()
        elif key in {"ed_megtubephones", "ed_meg_tubephones"}:
            mat_path = _DATA_DIR / "ed_MEGtubephones_32000.mat"
            if not mat_path.is_file():
                raise FileNotFoundError(
                    f"The MEG tubephones filter was not found at {mat_path}. "
                    "Place ed_MEGtubephones_32000.mat in tvl2020/data/."
                )
            mat_data = loadmat(mat_path)
            if "vecCoefficients" not in mat_data:
                raise ValueError(
                    f"{mat_path.name} does not contain the expected "
                    "'vecCoefficients' variable."
                )
            coeffs = np.asarray(
                mat_data["vecCoefficients"], dtype=np.float64
            ).squeeze()
        else:
            raise ValueError(
                "filter_type must be 'ff', 'df', 'ed', 'ed-megtubephones', "
                "a corresponding filter filename, or a 1-D coefficient array."
            )

    coeffs = np.asarray(coeffs, dtype=np.float64)
    if coeffs.ndim != 1 or coeffs.size not in (2049, 4097):
        raise ValueError(
            "The cochlear transfer filter must contain either 2049 or 4097 coefficients."
        )
    if not np.all(np.isfinite(coeffs)):
        raise ValueError("The cochlear transfer filter contains non-finite coefficients.")
    if coeffs.size == 4097 and not np.allclose(
        coeffs, coeffs[::-1], rtol=1e-10, atol=1e-12
    ):
        raise ValueError("A 4097-tap filter must be symmetric (linear phase).")
    return coeffs


def _sound_field_to_cochlea(
    x: np.ndarray,
    coeffs: np.ndarray,
    *,
    progress: bool = False,
    chunk_size: int = 262_144,
):
    """Apply the sound-field FIR and preserve the padded signal length.

    The original 2049-tap filters are minimum-phase and are applied causally,
    matching MATLAB's ``conv`` followed by removal of its final 2048 samples.
    The additional 4097-tap MEG-tubephone filter is symmetric and linear-phase;
    it is therefore applied with centred convolution to compensate its
    2048-sample (64 ms) group delay while retaining the same output length.
    """
    padding = 2048
    padded = np.concatenate(
        [np.zeros((padding, x.shape[1])), x, np.zeros((padding, x.shape[1]))], axis=0
    )

    if coeffs.size == 4097:
        # Use overlap-add on bounded chunks to avoid allocating a full-recording
        # convolution buffer. Include a 2048-sample halo on each side of each
        # chunk, then retain only the requested centred-convolution samples.
        out = np.empty_like(padded, dtype=np.float64)
        starts = range(0, padded.shape[0], chunk_size)
        n_chunks = (padded.shape[0] + chunk_size - 1) // chunk_size
        for start in _progress_iter(
            starts,
            enabled=progress,
            total=n_chunks,
            description="Cochlear filtering (linear-phase)",
            unit="chunk",
        ):
            stop = min(start + chunk_size, padded.shape[0])
            source_start = max(0, start - padding)
            source_stop = min(padded.shape[0], stop + padding)
            source = padded[source_start:source_stop]
            full_start = start + padding - source_start
            full_stop = stop + padding - source_start
            for channel in range(padded.shape[1]):
                full = signal.oaconvolve(
                    source[:, channel], coeffs, mode="full"
                )
                out[start:stop, channel] = full[full_start:full_stop]
        return out

    if not progress:
        return signal.lfilter(coeffs, [1.0], padded, axis=0)

    # Keep the lfilter state between blocks so the result is equivalent to one
    # uninterrupted call, while exposing progress for long recordings.
    out = np.empty_like(padded, dtype=np.float64)
    zi = np.zeros((coeffs.size - 1, x.shape[1]), dtype=np.float64)
    starts = range(0, padded.shape[0], chunk_size)
    n_chunks = (padded.shape[0] + chunk_size - 1) // chunk_size
    for start in _progress_iter(
        starts,
        enabled=True,
        total=n_chunks,
        description="Cochlear filtering",
        unit="chunk",
    ):
        stop = min(start + chunk_size, padded.shape[0])
        out[start:stop], zi = signal.lfilter(
            coeffs,
            [1.0],
            padded[start:stop],
            axis=0,
            zi=zi,
        )
    return out


def _build_spectral_layout():
    """Prepare exact FFT-bin/window assignments from SignalSegment2Spectrum.m."""
    fs, nfft = _FS_MODEL, _N_FFT
    delta_f = fs / nfft
    limiting_f = np.asarray([20, 80, 500, 1250, 2540, 4050, 15000], dtype=float)
    # MATLAB's one-based indices, converted to zero-based slice boundaries.
    limiting_idx = np.floor(limiting_f / delta_f).astype(int) + 1
    window_for_bin = np.full(nfft // 2 + 1, -1, dtype=np.int8)
    for i in range(6):
        window_for_bin[limiting_idx[i] - 1 : limiting_idx[i + 1]] = i

    # The model excludes DC and bins above the 15 kHz upper limiting frequency.
    bins = np.arange(1, limiting_idx[-1], dtype=np.int64)
    window_ids = window_for_bin[bins]
    if np.any(window_ids < 0):
        raise RuntimeError("Internal error: one or more model FFT bins were not assigned.")

    windows = []
    for i in range(6):
        window_length = nfft // (2**i)
        hann = signal.windows.hann(window_length, sym=True)
        window = np.zeros(nfft, dtype=np.float64)
        offset = (nfft - window_length) // 2
        window[offset : offset + window_length] = hann
        windows.append(window)
    frequencies = bins * delta_f
    return bins, window_ids, windows, frequencies


@lru_cache(maxsize=1)
def _model_constants():
    """Precompute static auditory-filter matrices and specific-loudness constants."""
    bins, window_ids, windows, frequencies = _build_spectral_layout()
    f = frequencies
    erb = 24.673 * (0.004368 * f + 1.0)
    p = 4.0 * f / erb

    # InputLevelPerERB: rows are source tones, columns are evaluated frequencies.
    relative = (f[None, :] - f[:, None]) / f[:, None]
    relative = np.abs(np.minimum(relative, 4.0))
    pg = p[:, None] * relative
    input_weight = (1.0 + pg) * np.exp(-pg)

    # OutputPowerAtERBNumbers025: relative distance from each ERB centre.
    erb_centres = _ERB_CENTRES.copy()
    fc = 10.0 ** (erb_centres / 21.366)  # invert 21.366*log10(0.004368*f+1)
    fc = (fc - 1.0) / 0.004368
    erb_fc = 24.673 * (0.004368 * fc + 1.0)
    p_fc = 4.0 * fc / erb_fc
    p_1000 = 4.0 * 1000.0 / (24.673 * (0.004368 * 1000.0 + 1.0))
    relative_out = (f[:, None] - fc[None, :]) / fc[None, :]
    relative_out = np.abs(np.minimum(relative_out, 4.0))
    is_above = f[:, None] >= fc[None, :]

    # Excitation threshold table; the MATLAB linear interpolation is constant
    # outside the tabulated endpoints, matching np.interp here.
    threshold_f = np.asarray(
        [50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 750, 800, 1000],
        dtype=np.float64,
    )
    threshold_db = np.asarray(
        [28.18, 23.90, 19.20, 15.68, 12.67, 10.09, 8.08, 6.30, 5.30, 4.50, 3.63,
         3.63, 3.63, 3.63, 3.63],
        dtype=np.float64,
    )
    threshold_fc_db = np.interp(fc, threshold_f, threshold_db)
    threshold_power = 10.0 ** (threshold_fc_db / 10.0)
    g_gain = 10.0 ** (3.63 / 10.0) / threshold_power
    gain_db = 10.0 * np.log10(g_gain)

    # get_A table from the supplied MATLAB function.
    gain_a_x = np.arange(-25.0, 0.0001, 0.5)
    gain_a_y = np.asarray(
        [
            8.7923, 8.6584, 8.5245, 8.3906, 8.2567, 8.1324, 8.0095, 7.8866,
            7.7637, 7.6408, 7.5179, 7.4268, 7.3366, 7.2468, 7.1562, 7.0661,
            6.9759, 6.8857, 6.7984, 6.7153, 6.6322, 6.5420, 6.4518, 6.3616,
            6.2714, 6.1834, 6.1002, 6.0169, 5.9336, 5.8504, 5.7671, 5.6998,
            5.6328, 5.5705, 5.5082, 5.4459, 5.3837, 5.3214, 5.2591, 5.1969,
            5.1346, 5.0806, 5.0287, 4.9768, 4.9249, 4.8730, 4.8211, 4.7692,
            4.7173, 4.6654, 4.6135,
        ],
        dtype=np.float64,
    )
    a = np.interp(gain_db, gain_a_x, gain_a_y)

    alpha_x = np.asarray([-25.0, -20.0, -15.0, -10.0, -5.0, 0.0])
    alpha_y = np.asarray([0.26692, 0.25016, 0.23679, 0.22228, 0.21055, 0.20000])
    alpha = np.interp(gain_db, alpha_x, alpha_y)

    return {
        "bins": bins,
        "window_ids": window_ids,
        "windows": windows,
        "frequencies": f,
        "input_weight": input_weight,
        "fc": fc,
        "p_fc": p_fc,
        "p_1000": p_1000,
        "relative_out": relative_out,
        "is_above": is_above,
        "threshold_power": threshold_power,
        "g_gain": g_gain,
        "alpha": alpha,
        "a": a,
    }


if njit is not None:  # pragma: no branch
    @njit(cache=True, parallel=True)
    def _output_power_to_specific_loudness_numba(
        source_power,
        input_levels,
        p_fc,
        p_1000,
        relative_out,
        is_above,
        threshold_power,
        gain,
        alpha,
        a,
    ):
        """Fused ERB mapping: avoids allocating batch x frequency x ERB arrays."""
        n_rows, n_freq = source_power.shape
        n_erb = p_fc.size
        result = np.zeros((n_rows, n_erb), dtype=np.float64)
        constant = 0.0629713609326
        for row in prange(n_rows):
            for erb_idx in range(n_erb):
                centre_p = p_fc[erb_idx]
                lower_scale = 0.35 * (centre_p / p_1000)
                excitation = 0.0
                for freq_idx in range(n_freq):
                    if is_above[erb_idx, freq_idx]:
                        p = centre_p
                    else:
                        p = centre_p - lower_scale * (input_levels[row, freq_idx] - 51.0)
                    pg = p * relative_out[erb_idx, freq_idx]
                    weight = (1.0 + pg) * math.exp(-pg)
                    excitation += source_power[row, freq_idx] * weight

                if excitation < 0.0:
                    excitation = 0.0
                base = math.pow(gain[erb_idx] * excitation + a[erb_idx], alpha[erb_idx])
                base -= math.pow(a[erb_idx], alpha[erb_idx])
                if excitation >= 1.0e10:
                    value = constant * math.pow(excitation / 1.0707, 0.2)
                elif excitation <= threshold_power[erb_idx]:
                    ratio = 2.0 * excitation / (excitation + threshold_power[erb_idx])
                    value = constant * math.pow(ratio, 1.5) * base
                else:
                    value = constant * base
                result[row, erb_idx] = value
        return result


def _specific_loudness_from_spectrum(
    power: np.ndarray, calibration_db_spl: float, use_numba: bool = True
):
    """Convert a batch of two-ear FFT powers to specific loudness.

    ``power`` has shape (batch, selected FFT bins, 2). This is the expensive
    stationary mapping; all static source/ERB weighting is precomputed.
    """
    c = _model_constants()
    batch = power.shape[0]
    # Flatten ears into the batch dimension so a single matrix multiply handles
    # the two channels and all frames in this chunk.
    ears = power.transpose(0, 2, 1).reshape(batch * 2, power.shape[1])
    row_nonzero = np.any(ears > 0.0, axis=1)
    specific = np.zeros((batch * 2, _N_ERB), dtype=np.float64)
    if not np.any(row_nonzero):
        return specific.reshape(batch, 2, _N_ERB)

    active = ears[row_nonzero]
    input_bin_power = active @ c["input_weight"]
    input_levels = 10.0 * np.log10(input_bin_power)

    if use_numba and njit is not None:
        values = _output_power_to_specific_loudness_numba(
            np.ascontiguousarray(active),
            np.ascontiguousarray(input_levels),
            c["p_fc"],
            c["p_1000"],
            np.ascontiguousarray(c["relative_out"].T),
            np.ascontiguousarray(c["is_above"].T),
            c["threshold_power"],
            c["g_gain"],
            c["alpha"],
            c["a"],
        )
    else:
        # Pure NumPy fallback. This is convenient but allocates several
        # batch x frequency x ERB arrays; Numba fuses these operations.
        p_lower = (
            c["p_fc"][None, None, :]
            - 0.35
            * (c["p_fc"] / c["p_1000"])[None, None, :]
            * (input_levels[:, :, None] - 51.0)
        )
        p = np.where(c["is_above"][None, :, :], c["p_fc"][None, None, :], p_lower)
        pg = p * c["relative_out"][None, :, :]
        weights = (1.0 + pg) * np.exp(-pg)
        excitation = np.sum(active[:, :, None] * weights, axis=1)
        excitation = np.maximum(excitation, 0.0)
        threshold = c["threshold_power"][None, :]
        gain = c["g_gain"][None, :]
        alpha = c["alpha"][None, :]
        a = c["a"][None, :]
        n1_base = (gain * excitation + a) ** alpha - a**alpha
        n1 = 0.0629713609326 * n1_base
        n2 = (
            0.0629713609326
            * (2.0 * excitation / (excitation + threshold)) ** 1.5
            * n1_base
        )
        n3 = 0.0629713609326 * (excitation / 1.0707) ** 0.2
        values = np.where(excitation <= threshold, n2, n1)
        values = np.where(excitation >= 1.0e10, n3, values)
    specific[row_nonzero] = values
    return specific.reshape(batch, 2, _N_ERB)


def _instantaneous_specific_loudness(
    filtered_signal: np.ndarray,
    calibration_db_spl: float,
    batch_size: int = 128,
    use_numba: bool = True,
    progress: bool = False,
):
    """Batched equivalent of FilteredSignal2MonauralInstantaneousSpecificLoudness.m."""
    c = _model_constants()
    n_segments = (filtered_signal.shape[0] - _N_FFT) // _HOP
    n_frames = n_segments + 1
    bins = c["bins"]
    window_ids = c["window_ids"]
    windows = c["windows"]
    n_bins = bins.size
    output = np.zeros((n_frames, 2, _N_ERB), dtype=np.float64)
    calibration_gain = 10.0 ** (calibration_db_spl / 10.0)
    hann_correction = 10.0 ** (3.32 / 10.0)
    sample_offsets = np.arange(_N_FFT, dtype=np.int64)

    # Precompute the destinations for the six overlapping FFT bands. MATLAB's
    # later assignments overwrite shared boundary bins, which window_ids does.
    destinations = [np.flatnonzero(window_ids == i) for i in range(6)]

    starts = range(0, n_frames, batch_size)
    n_batches = (n_frames + batch_size - 1) // batch_size
    for start in _progress_iter(
        starts,
        enabled=progress,
        total=n_batches,
        description="Frame-wise loudness analysis",
        unit="batch",
    ):
        stop = min(start + batch_size, n_frames)
        frame_numbers = np.arange(start, stop, dtype=np.int64)
        indices = frame_numbers[:, None] * _HOP + sample_offsets[None, :]
        frames = filtered_signal[indices]  # batch x 2048 x 2
        combined_power = np.zeros((stop - start, n_bins, 2), dtype=np.float64)

        for window_idx, dst in enumerate(destinations):
            if dst.size == 0:
                continue
            spectrum = fft.rfft(
                frames * windows[window_idx][None, :, None], axis=1, workers=1
            )
            amp = np.abs(spectrum[:, bins[dst], :]) / _N_FFT
            # Selected bins exclude both DC and Nyquist: MATLAB doubles all of them.
            amp *= 2.0
            intensity = amp * amp
            intensity *= (
                hann_correction
                * (2.0**window_idx)
                * calibration_gain
            )
            combined_power[:, dst, :] = intensity

        output[start:stop] = _specific_loudness_from_spectrum(
            combined_power, calibration_db_spl, use_numba=use_numba
        )

    # MATLAB removes 32 ms at both ends after adding 64 ms of zero-padding.
    output = output[32:-32]
    if output.shape[0] == 0:
        raise RuntimeError("The input is too short to produce loudness frames.")
    output[0, :, :] = 0.0
    return output[:, 0, :], output[:, 1, :]


def _agc_python(
    x: np.ndarray,
    attack: float,
    release: float,
    *,
    progress: bool = False,
    description: str = "Temporal smoothing",
):
    """Frame-wise attack/release smoother (vectorised over frequency bins)."""
    y = np.empty_like(x, dtype=np.float64)
    previous = np.zeros(x.shape[1], dtype=np.float64)
    frames = range(x.shape[0])
    for i in _progress_iter(
        frames,
        enabled=progress,
        total=x.shape[0],
        description=description,
        unit="frame",
    ):
        current = x[i]
        alpha = np.where(current > previous, attack, release)
        previous = alpha * current + (1.0 - alpha) * previous
        y[i] = previous
    return y


if njit is not None:  # pragma: no branch
    @njit(cache=True)
    def _agc_numba_chunk(x, attack, release, previous):
        out = np.empty_like(x)
        n_frames, n_features = x.shape
        for i in range(n_frames):
            for j in range(n_features):
                current = x[i, j]
                if current > previous[j]:
                    alpha = attack
                else:
                    alpha = release
                value = alpha * current + (1.0 - alpha) * previous[j]
                out[i, j] = value
                previous[j] = value
        return out, previous

    @njit(cache=True)
    def _agc_numba(x, attack, release):
        previous = np.zeros(x.shape[1], dtype=np.float64)
        out, _ = _agc_numba_chunk(x, attack, release, previous)
        return out


def _agc(
    x: np.ndarray,
    attack: float,
    release: float,
    use_numba: bool,
    *,
    progress: bool = False,
    description: str = "Temporal smoothing",
):
    if use_numba and njit is not None:
        values = np.ascontiguousarray(x, dtype=np.float64)
        if not progress:
            return _agc_numba(values, attack, release)

        # Process independent blocks while carrying the recurrence state
        # forward, making the Numba path observable without changing results.
        chunk_size = 10_000
        out = np.empty_like(values)
        previous = np.zeros(values.shape[1], dtype=np.float64)
        starts = range(0, values.shape[0], chunk_size)
        n_chunks = (values.shape[0] + chunk_size - 1) // chunk_size
        for start in _progress_iter(
            starts,
            enabled=True,
            total=n_chunks,
            description=description,
            unit="chunk",
        ):
            stop = min(start + chunk_size, values.shape[0])
            out[start:stop], previous = _agc_numba_chunk(
                values[start:stop], attack, release, previous
            )
        return out
    return _agc_python(
        x,
        attack,
        release,
        progress=progress,
        description=description,
    )


def _smooth_binaural_specific_loudness(left: np.ndarray, right: np.ndarray):
    """Port of MonauralSpecificLoudness2BinauralLoudness025.m."""
    g = np.arange(-18.0, 18.0001, 0.25)
    weights = np.exp(-((0.08 * g) ** 2))
    weights /= weights.sum()
    # MATLAB conv(W, x, 'full')(73:222) is the centred 150-point convolution.
    left_smooth = ndimage.convolve1d(
        left, weights, axis=1, mode="constant", cval=0.0, origin=0
    )
    right_smooth = ndimage.convolve1d(
        right, weights, axis=1, mode="constant", cval=0.0, origin=0
    )
    left_smooth += 1.0e-13
    right_smooth += 1.0e-13

    exponent = 1.5978
    ratio_lr = right_smooth / left_smooth
    ratio_rl = left_smooth / right_smooth
    # Stable sech(x)**p: log(sech(x)) = log(2) - logaddexp(x, -x).
    log_sech_lr = math.log(2.0) - np.logaddexp(ratio_lr, -ratio_lr)
    log_sech_rl = math.log(2.0) - np.logaddexp(ratio_rl, -ratio_rl)
    inhib_left = 2.0 / (1.0 + np.exp(exponent * log_sech_lr))
    inhib_right = 2.0 / (1.0 + np.exp(exponent * log_sech_rl))
    return left / inhib_left, right / inhib_right


def compute_loudness(
    audio: Union[str, Path, ArrayLike],
    sample_rate: int | None = None,
    calibration_db_spl: float | None = None,
    filter_type: Union[str, Path, np.ndarray] = "ff",
    *,
    batch_size: int = 128,
    use_numba: bool = True,
    matlab_legacy_flatten: bool = False,
    progress: bool = False,
) -> TVLResult:
    """Calculate TVL time-varying loudness from an audio file or sample array.

    Parameters
    ----------
    audio:
        Audio filename, mono array ``(n_samples,)``, or mono/stereo array with
        shape ``(n_samples, channels)``. Float arrays should normally be scaled
        to [-1, 1].
    sample_rate:
        Sampling rate in Hz. Required for arrays; inferred from audio files.
    calibration_db_spl:
        ``dBMax`` from the MATLAB code: SPL in dB of a full-scale sinusoid with
        peak amplitude 1. This is a calibration parameter, not a normalisation.
    filter_type:
        ``'ff'`` (free field), ``'df'`` (diffuse field), ``'ed'`` (ear drum),
        or ``'ed-megtubephones'`` (4097-tap linear-phase MEG tubephone filter).
        The original MATLAB filenames (e.g. ``'ff_32000.mat'``) are also accepted.
    batch_size:
        Number of 1 ms frames processed together. Larger batches reduce
        overhead; 64-128 is a sensible starting range.
    use_numba:
        Use Numba for the sequential attack/release recurrences when installed.
    matlab_legacy_flatten:
        Reproduce ``s = s(:)`` in the supplied MATLAB entry point. This flattens
        stereo channels in column-major order and duplicates the result to both
        ears. The default (False) preserves true left/right channels.
    progress:
        Print processing stages and progress updates for resampling, cochlear
        filtering, frame-wise loudness analysis, and non-Numba smoothing. The
        command-line interface enables this by default.

    Returns
    -------
    TVLResult
        Complete loudness outputs. ``result.as_legacy_tuple()`` gives the five
        return values in the order of MATLAB ``tv2018.m``.
    """
    if calibration_db_spl is None:
        raise ValueError("calibration_db_spl is required (MATLAB parameter dBMax).")
    if not np.isfinite(calibration_db_spl):
        raise ValueError("calibration_db_spl must be finite.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    _status("Loading audio", progress)
    x, fs = _load_audio(audio, sample_rate)
    _status(
        f"Loaded {x.shape[0]:,} samples at {fs:,} Hz "
        f"({x.shape[0] / fs:.2f} s, {x.shape[1]} channel(s))",
        progress,
    )
    if matlab_legacy_flatten and x.shape[1] == 2:
        mono = x.reshape(-1, order="F")[:, None]
        x = np.repeat(mono, 2, axis=1)

    if fs == _FS_MODEL:
        _status("Audio is already at 32 kHz; resampling skipped", progress)
    x = _resample_to_32k(x, fs, progress=progress)
    coeffs = _load_filter(filter_type)
    _status(f"Applying {str(filter_type).upper()} sound-field filter", progress)
    cochlear = _sound_field_to_cochlea(x, coeffs, progress=progress)

    instant_left, instant_right = _instantaneous_specific_loudness(
        cochlear,
        float(calibration_db_spl),
        batch_size=batch_size,
        use_numba=use_numba,
        progress=progress,
    )

    # The two channels are smoothed independently before binaural inhibition.
    short_spec_left = _agc(
        instant_left,
        attack=0.045,
        release=0.033,
        use_numba=use_numba,
        progress=progress,
        description="Short-term smoothing (left)",
    )
    short_spec_right = _agc(
        instant_right,
        attack=0.045,
        release=0.033,
        use_numba=use_numba,
        progress=progress,
        description="Short-term smoothing (right)",
    )

    _status("Combining binaural specific loudness", progress)
    short_left_spec_binaural, short_right_spec_binaural = (
        _smooth_binaural_specific_loudness(short_spec_left, short_spec_right)
    )
    short_left = np.sum(short_left_spec_binaural, axis=1) / 4.0
    short_right = np.sum(short_right_spec_binaural, axis=1) / 4.0
    short_total = short_left + short_right

    long_left = _agc(
        short_left[:, None],
        attack=0.01,
        release=0.00133,
        use_numba=use_numba,
        progress=progress,
        description="Long-term smoothing (left)",
    )[:, 0]
    long_right = _agc(
        short_right[:, None],
        attack=0.01,
        release=0.00133,
        use_numba=use_numba,
        progress=progress,
        description="Long-term smoothing (right)",
    )[:, 0]
    long_total = long_left + long_right

    instantaneous_left = np.sum(instant_left, axis=1) / 4.0
    instantaneous_right = np.sum(instant_right, axis=1) / 4.0

    return TVLResult(
        loudness_sone=float(np.max(long_total)),
        short_term_loudness=short_total,
        long_term_loudness=long_total,
        instantaneous_loudness_left=instantaneous_left,
        instantaneous_loudness_right=instantaneous_right,
        short_term_loudness_left=short_left,
        short_term_loudness_right=short_right,
        long_term_loudness_left=long_left,
        long_term_loudness_right=long_right,
        instantaneous_specific_loudness_left=instant_left,
        instantaneous_specific_loudness_right=instant_right,
        short_term_specific_loudness_left=short_spec_left,
        short_term_specific_loudness_right=short_spec_right,
    )


# MATLAB routine name retained as a discoverable alias.
tv2018 = compute_loudness
