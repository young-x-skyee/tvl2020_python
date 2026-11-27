# TVL time-varying loudness — Python folder implementation

This folder contains a runnable Python port of the **`tv2018.m` implementation** found inside the supplied `auditory/TVL_2020/ISO_532-3/` directory. Although the parent folder is named `TVL_2020`, the callable MATLAB implementation in the archive is named `tv2018.m`; its header describes the Moore, Glasberg & Schlittenlacher (2016) time-varying loudness model. There is no separate `tvl2020.m` implementation in the archive.

The main processing path includes resampling to 32 kHz, sound-field-to-cochlea filtering (`ff`, `df`, or `ed`), six windowed FFT bands, auditory input-level and excitation-pattern calculations, specific loudness, binaural inhibition, and short-/long-term attack-release smoothing. MATLAB files are **not** required at runtime. Model coefficient data are stored in `tvl2020/data/`.

## 1. Extract and run directly from this folder

No wheel build and no `pip install -e .` step are required. Extract the ZIP, open a terminal in the extracted `tvl2020_python` directory (the directory containing `requirements.txt`), and install the runtime dependencies:

### Linux / macOS

```bash
cd tvl2020_python
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
# Optional, recommended for faster processing:
python -m pip install numba
```

### Windows PowerShell

```powershell
Set-Location tvl2020_python
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
# Optional, recommended for faster processing:
python -m pip install numba
```

Then run the command from the same `tvl2020_python` directory:

```bash
python -m tvl2020 path/to/stimulus.wav \
    --calibration-db-spl 100 \
    --stimulus-length 403 \
    --filter ff \
    --output-prefix results/stimulus
```

PowerShell can use the same command on one line, or use PowerShell backticks for line continuation. This writes `results/stimulus.npz`.

The command-line interface can also be inspected with:

```bash
python -m tvl2020 --help
```

## 2. Set `stimulus_length` explicitly

`stimulus_length` is the stimulus duration in **seconds**. TVL time-series outputs are sampled at 1 kHz, so the NPZ contains exactly:

```python
n_samples = round(stimulus_length * 1000)
```

samples for each transform. For example, `--stimulus-length 403` saves 403,000 values per transform, each with shape `(403000,)`. Durations must resolve to an integer number of milliseconds. The program raises an error if the computed result does not contain enough frames; it does not pad the output.

The same option is available through the Python API:

```python
from tvl2020 import compute_loudness

STIMULUS_LENGTH = 403  # seconds; edit this for each stimulus

result = compute_loudness(
    "path/to/stimulus.wav",
    calibration_db_spl=100,  # MATLAB dBMax
    filter_type="ff",       # "ff", "df", or "ed"
    batch_size=256,
)

npz_path = result.save(
    "results/stimulus",
    stimulus_length=STIMULUS_LENGTH,
)
print(npz_path)
```

If using the Python API, also add `import numpy as np` before loading the saved file.

## 3. NPZ contents and downstream loading

The compressed NPZ contains **only** these 11 keys:

- `IL`: left-channel instantaneous loudness.
- `IL1`–`IL9`: left-channel instantaneous specific loudness summed over the nine ERB ranges in `save_as_mat4.m`.
- `STL`: left-channel short-term loudness.

Every value is a flat one-dimensional array with shape `(stimulus_length * 1000,)` (for integer-second durations), not a `(400, 1000)` matrix. The ERB ranges retain the one-bin overlaps of MATLAB's inclusive indexing (1:16, 16:32, ...).

Load the file exactly as in the downstream transform code:

```python
trans_dict = np.load(str(transform_path_without_suffix.with_suffix(".npz")))
func = np.array(trans_dict[trans_name], dtype=float)
```

The arrays are deliberately saved without additional metadata keys, so `trans_dict.files` contains only `IL`, `IL1`, ..., `IL9`, and `STL`.

## 4. Using audio arrays instead of files

```python
import soundfile as sf
from tvl2020 import compute_loudness

samples, fs = sf.read("path/to/stimulus.wav", always_2d=True)
result = compute_loudness(samples, sample_rate=fs, calibration_db_spl=100)
result.save("results/stimulus", stimulus_length=403)
```

Mono input is duplicated to both ears. Stereo input is retained as left/right channels. Arrays may be shaped `(n_samples,)`, `(n_samples, 1)`, or `(n_samples, 2)`; channel-first 2-D arrays are also accepted. Float arrays are expected to use the usual audio full-scale range (typically `[-1, 1]`). Integer PCM arrays are scaled to full scale automatically.

`calibration_db_spl` is the MATLAB `dBMax` parameter: the SPL in dB of a full-scale sinusoid with peak amplitude 1. It is not a target loudness and the signal is not automatically normalised.

## 5. Other outputs

`TVLResult` contains the five headline outputs from MATLAB `tv2018.m` via `result.as_legacy_tuple()`:

1. Peak long-term loudness (scalar, sones).
2. Short-term binaural loudness (1 kHz time series, sones).
3. Long-term binaural loudness (1 kHz time series, sones).
4. Instantaneous loudness, left (1 kHz time series, sones).
5. Instantaneous loudness, right (1 kHz time series, sones).

It also exposes separate left/right short- and long-term totals, plus instantaneous and short-term specific-loudness matrices (150 ERB-rate bins). `result.save_full(prefix)` writes an optional diagnostic NPZ containing all result arrays and a per-ear CSV; this is separate from the compact 11-key transform export described above.

## 6. Differences and validation cautions

- **Stereo handling:** the supplied `tv2018.m` contains `s = s(:)`, which flattens a stereo matrix in MATLAB column-major order before passing it to the binaural routine. This port preserves stereo channels by default. Set `matlab_legacy_flatten=True` in `compute_loudness()` to reproduce the flatten-and-duplicate behaviour.
- **Resampling edge handling:** the original polyphase routine's padding is insufficient for some upsampling ratios. This port extends constant-edge padding only as much as needed to keep the same FIR indexing valid.
- Plotting, text report formatting, and the Annex B/C validation harness are omitted.
- A direct MATLAB-versus-Python output comparison has not yet been performed because MATLAB/Octave was not available in the development environment. Internal checks cover array shapes, finite values, consistency between the NumPy and Numba paths, resampler indexing, and a bundled short WAV example. Exact numerical equivalence to MATLAB is therefore not yet independently certified.

## 7. Performance

The port batches FFT frames, precomputes static auditory weighting matrices, uses compiled Numba loops for dynamic ERB mapping and attack/release recurrences when Numba is installed, and replaces MATLAB resampling loops with chunked polyphase operations. `batch_size=128`–`512` is a useful starting range; larger values trade memory for less overhead.
