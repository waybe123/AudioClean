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
