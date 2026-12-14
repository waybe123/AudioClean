![Mark](docs/logo.svg)
# AudioClean

Enhance short recordings with spectral subtraction, Wiener gain or neural ratio masks.

```mermaid
flowchart LR
Audio --> STFT --> Magnitude --> CNN_or_GRU --> Mask
STFT --> Apply
Mask --> Apply --> ISTFT
```

Before running the benchmark, clone the repository and run `python examples/download.py` in the checkout. See [attribution and licenses](docs/DATA.md). Download gru.safetensors from the release to run `audioclean enhance --config job.json` with `{"path":"input.wav","output":"new.wav","checkpoint":"gru.safetensors"}`. Output paths must be new. For training, provide matching equal-length WAVs under clean and noisy subdirectories.

Classical noise magnitude uses the temporal lower quartile per bin, assuming gaps in speech. Neural models minimize squared error to the clean magnitude fraction for 15 epochs. FSDD speakers jackson and nicolas train with rain 17367, theo validates with 21189, yweweler tests with 26222. Ten clips per speaker at -5, 0, 5, 10 and 20 dB. Test metrics average 50 mixtures. The classical methods won this small comparison.

![Waveforms and spectra](benchmarks/signals.png)
![SNR gain, SI-SDR and training loss](benchmarks/quality.png)

**Limitations.** 8 kHz, short digits and rain only. Streaming uses CPU mono GRU state, 128-sample Hann windows and a 32-sample hop. Initial frame buffering is 16 ms plus caller chunk scheduling. Measured processing excludes audio hardware and file I/O. Demo audio and weights use CC BY-SA 4.0.


## Install and reproduce

Python 3.12.16 tested. Install a matching PyTorch build first for CUDA.

```sh
pip install git+https://github.com/waybe123/AudioClean.git@v1.0.0
audioclean --version
audioclean benchmark
```

```python
from audioclean import benchmark

if __name__ == "__main__":
    print(benchmark(seed=42))
```

CLI commands take keyword arguments via `--config path.json`. See [API](docs/API.md), [data](docs/DATA.md) and [development notes](DEVELOPMENT_STATUS.md).

## Reference run

Windows 11 x64, i7-12700H, 16 GB, CPU, Python 3.12.16, Torch 2.9.1+cu128, seed 42. Process high-water RAM includes earlier trials. No GPU benchmark. Single run, timing includes cold starts.

| Method | snr | Train s | Peak MB |
|---|---:|---:|---:|
| noisy | 6.00000 | 0.000 | 554.7 |
| subtraction | 9.33080 | 0.000 | 562.0 |
| wiener | 7.89755 | 0.000 | 562.0 |
| cnn | 7.52020 | 6.998 | 721.2 |
| gru | 7.45929 | 5.626 | 729.8 |
| stream | 7.42454 | 0.000 | 729.8 |


![Comparison](benchmarks/comparison.png)

Local pytest result with statement coverage

```
TOTAL                          266     97    64%
3 passed in 7.22s
```
