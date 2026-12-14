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
