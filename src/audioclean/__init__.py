import argparse
import json
import logging
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn


def resources():
    info = psutil.Process().memory_info()
    return {
        "peak_ram_mb": round(getattr(info, "peak_wset", info.rss) / 1e6, 2),
        "cuda_peak_mb": round(torch.cuda.max_memory_allocated() / 1e6, 2)
        if torch.cuda.is_initialized()
        else None,
    }


def main():
    parser = argparse.ArgumentParser(prog="audioclean")
    parser.add_argument("--version", action="version", version="1.0.0")
    parser.add_argument("command", choices=commands)
    parser.add_argument("--config", type=Path, help="JSON keyword arguments")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    print(
        json.dumps(
            commands[args.command](
                **(json.loads(args.config.read_text()) if args.config else {})
            ),
            default=str,
            indent=2,
        )
    )


import math
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf


class AudioLoader:
    @staticmethod
    def load(path, rate=8000, mono=True, normalize=False):
        x, s = sf.read(path, always_2d=True, dtype="float32")
        t = torch.from_numpy(x.T.copy())
        if not t.numel() or not t.isfinite().all():
            raise ValueError("Invalid audio")
        if rate and rate != s:
            n = round(t.size(-1) * rate / s)
            spec = torch.fft.rfft(t, norm="forward")
            t = torch.fft.irfft(spec[..., : n // 2 + 1], n=n, norm="forward")
        if normalize:
            t = t / t.abs().max().clamp_min(1e-7)
        return t.mean(0) if mono else t

    @staticmethod
    def write(path, x, rate=8000):
        if not x.isfinite().all():
            raise ValueError("Nonfinite samples")
        with Path(path).open("xb") as f:
            sf.write(
                f,
                x.detach().cpu().clamp(-1, 1).numpy().T,
                rate,
                format=Path(path).suffix[1:].upper(),
            )
        if sf.info(path).frames != x.shape[-1] or sf.info(path).samplerate != rate:
            raise ValueError("Duration or rate mismatch")
        return str(path)


class STFTProcessor:
    def __init__(self, n_fft=128, hop=32):
        self.n = n_fft
        self.h = hop

    def transform(self, x):
        return torch.stft(
            x,
            self.n,
            self.h,
            window=torch.hann_window(self.n, device=x.device),
            return_complex=True,
            pad_mode="constant",
        )

    def inverse(self, z, length):
        return torch.istft(
            z,
            self.n,
            self.h,
            window=torch.hann_window(self.n, device=z.device),
            length=length,
        )


stft = STFTProcessor()


class NoiseMixer:
    @staticmethod
    def mix(clean, snr=5, noise="white", rate=8000):
        n = torch.randn_like(clean)
        if isinstance(noise, torch.Tensor):
            n = noise
        elif noise == "pink":
            n = torch.fft.irfft(
                torch.fft.rfft(n)
                / torch.arange(n.shape[-1] // 2 + 1, device=n.device)
                .clamp_min(1)
                .sqrt(),
                n=n.shape[-1],
            )
        elif noise == "hum":
            n = torch.sin(
                torch.arange(clean.shape[-1], device=n.device) * 2 * math.pi * 50 / rate
            )
        elif noise == "impulse":
            n = n * (torch.rand_like(n) < 0.01)
        elif noise == "echo":
            n = F.pad(clean[..., :-400], (400, 0))
        elif noise != "white":
            raise ValueError("Unsupported noise")
        if min(clean.norm(), n.norm()) <= 1e-8:
            raise ValueError("Cannot set SNR for silence")
        y = clean + n * clean.norm() / n.norm() * 10 ** (-snr / 20)
        gain = 0.98 / torch.maximum(clean.abs().max(), y.abs().max()).clamp_min(0.98)
        return y * gain, clean * gain


class SpectralSubtraction:
    def mask(self, a, n):
        return (1 - n / a.clamp_min(1e-7)).clamp(0.02, 1)

    def __call__(self, x):
        z = stft.transform(x)
        a = z.abs()
        return stft.inverse(
            z * self.mask(a, a.quantile(0.25, dim=-1, keepdim=True)), x.shape[-1]
        )


class WienerEnhancer(SpectralSubtraction):
    def mask(self, a, n):
        return (a.square() - n.square()).relu() / a.square().clamp_min(1e-9)


def filter_audio(x, low=80, high=3600, notch=50, gate=0.0, rate=8000):
    z = stft.transform(x)
    f = torch.fft.rfftfreq(128, 1 / rate, device=x.device)[:, None]
    return stft.inverse(
        z * ((f >= low) & (f <= high) & ((f - notch).abs() > 30) & (z.abs() >= gate)),
        x.shape[-1],
    )


class SpectralMaskNetwork(nn.Module):
    def __init__(self, hidden=12, depth=2):
        super().__init__()
        layers = []
        for i in range(depth):
            layers.extend(
                [nn.Conv2d(hidden if i else 1, hidden, 3, padding=1), nn.ReLU()]
            )
        self.net = nn.Sequential(*layers, nn.Conv2d(hidden, 1, 1), nn.Sigmoid())

    def forward(self, a):
        return self.net(a.log1p().unsqueeze(1)).squeeze(1)


class RecurrentEnhancementNetwork(nn.Module):
    def __init__(self, hidden=48):
        super().__init__()
        self.gru = nn.GRU(65, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 65)

    def step(self, a, state=None):
        x, state = self.gru(a.log1p().transpose(1, 2), state)
        return self.head(x).sigmoid().transpose(1, 2), state

    def forward(self, a):
        return self.step(a)[0]


def snr(x, y):
    return 10 * torch.log10(
        (x.square().sum(-1) + 1e-9) / ((x - y).square().sum(-1) + 1e-9)
    )


def sisdr(x, y):
    x = x - x.mean(-1, keepdim=True)
    y = y - y.mean(-1, keepdim=True)
    target = (
        x
        * (x * y).sum(-1, keepdim=True)
        / x.square().sum(-1, keepdim=True).clamp_min(1e-9)
    )
    return snr(target, y)


class EnhancementTrainer:
    def __init__(self, model, device="cpu"):
        self.m = model.to(device)
        self.device = device

    def fit(
        self,
        noisy,
        clean,
        epochs=12,
        loss="ratio",
        checkpoint=None,
        resume=False,
        amp=False,
        batch=8,
    ):
        if resume:
            self.m.load_state_dict(load_file(checkpoint))
        opt = torch.optim.AdamW(self.m.parameters(), 0.005)
        history = []
        for _ in range(epochs):
            losses = []
            for ids in torch.randperm(len(clean)).split(batch):
                x, y = clean[ids].to(self.device), noisy[ids].to(self.device)
                z = stft.transform(y)
                ref = stft.transform(x).abs()
                with torch.autocast(self.device, enabled=amp, dtype=torch.bfloat16):
                    mask = self.m(z.abs())
                mask = mask.float()
                est = stft.inverse(z * mask, x.shape[-1])
                target = ref / (ref + stft.transform(y - x).abs() + 1e-7)
                cost = {
                    "ratio": lambda: F.mse_loss(mask, target),
                    "l1": lambda: F.l1_loss(x, est),
                    "mse": lambda: F.mse_loss(x, est),
                    "spectral": lambda: F.l1_loss(ref, z.abs() * mask),
                    "log": lambda: F.l1_loss(ref.log1p(), (z.abs() * mask).log1p()),
                    "sisdr": lambda: -sisdr(x, est).mean(),
                }[loss]()
                opt.zero_grad()
                cost.backward()
                nn.utils.clip_grad_norm_(self.m.parameters(), 1.0)
                opt.step()
                losses.append(cost.item())
            history.append(sum(losses) / len(losses))
        if checkpoint:
            save_file(self.m.state_dict(), checkpoint)
        return history


class StreamingEnhancer:
    """128 sample causal frames at 8 kHz. Flush by feeding 128 zeros."""

    def __init__(self, model=None):
        self.m = model
        self.reset()

    def reset(self):
        self.buf = torch.zeros(96)
        self.ola = torch.zeros(128)
        self.state = None
        self.drop = 96

    @torch.no_grad()
    def push(self, x):
        self.buf = torch.cat([self.buf, x])
        out = []
        win = torch.hann_window(128)
        while len(self.buf) >= 128:
            z = torch.fft.rfft(self.buf[:128] * win)
            if self.m is not None:
                mask, self.state = self.m.step(z.abs()[None, :, None], self.state)
                z = z * mask.flatten()
            self.ola += torch.fft.irfft(z) * win / 1.5
            if self.drop:
                self.drop -= 32
            else:
                out.append(self.ola[:32].clone())
            self.ola = F.pad(self.ola[32:], (0, 32))
            self.buf = self.buf[32:]
        self.buf = self.buf.clone()
        return torch.cat(out) if out else torch.empty(0)

    def process(self, x, chunk=256):
        self.reset()
        return torch.cat([self.push(t) for t in F.pad(x, (0, 128)).split(chunk)])[
            : len(x)
        ]


class SpeechEnhancer:
    def __init__(self, architecture="gru_mask", device="auto"):
        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else device
        )
        self.m = {"gru_mask": RecurrentEnhancementNetwork, "cnn": SpectralMaskNetwork}[
            architecture
        ]().to(self.device)

    def load(self, path):
        self.m.load_state_dict(load_file(path))
        self.m.eval()
        return self

    @torch.no_grad()
    def enhance(self, path, output):
        x = AudioLoader.load(path, mono=False).to(self.device)
        z = stft.transform(x)
        return AudioLoader.write(output, stft.inverse(z * self.m(z.abs()), x.shape[-1]))


class AudioQualityEvaluator:
    @staticmethod
    def evaluate(x, y, p):
        return {
            "input_snr": snr(x, y).mean().item(),
            "snr": snr(x, p).mean().item(),
            "gain": (snr(x, p) - snr(x, y)).mean().item(),
            "sisdr": sisdr(x, p).mean().item(),
            "si_gain": (sisdr(x, p) - sisdr(x, y)).mean().item(),
            "mae": (x - p).abs().mean().item(),
            "spectral_mae": (stft.transform(x).abs() - stft.transform(p).abs())
            .abs()
            .mean()
            .item(),
        }


def pairs(root, speakers, rain, samples=4096):
    n = AudioLoader.load(Path(root) / f"1-{rain}-A-10.wav")
    out = []
    for s in speakers:
        for i in range(10):
            x = AudioLoader.load(Path(root) / f"{i}_{s}_0.wav", normalize=True)
            x = F.pad(x[:samples], (0, max(0, samples - len(x))))
            start = i * 3100
            for db in [-5, 0, 5, 10, 20]:
                out.append(NoiseMixer.mix(x, db, n[start : start + samples]))
    return tuple(torch.stack(a) for a in zip(*out))


def benchmark(seed=42, root="data", epochs=15, output=None):
    torch.manual_seed(seed)
    train = pairs(root, ["jackson", "nicolas"], 17367)
    vy, vx = pairs(root, ["theo"], 21189)
    y, x = pairs(root, ["yweweler"], 26222)
    rows = []
    for name, m in zip(
        ["noisy", "subtraction", "wiener", "cnn", "gru", "stream"],
        [
            None,
            SpectralSubtraction(),
            WienerEnhancer(),
            SpectralMaskNetwork(),
            RecurrentEnhancementNetwork(),
            None,
        ],
    ):
        seconds = 0
        hist = []
        val = None
        if isinstance(m, nn.Module):
            start = time.perf_counter()
            hist = EnhancementTrainer(m).fit(*train, epochs)
            seconds = time.perf_counter() - start
            if output:
                save_file(m.state_dict(), str(Path(output) / (name + ".safetensors")))
            if name == "gru":
                gru = m
            with torch.no_grad():
                z = stft.transform(vy)
                val = snr(vx, stft.inverse(z * m(z.abs()), vx.size(-1))).mean().item()
        with torch.no_grad():
            t = time.perf_counter()
            if name == "stream":
                p = torch.stack([StreamingEnhancer(gru).process(a) for a in y])
            elif isinstance(m, nn.Module):
                z = stft.transform(y)
                p = stft.inverse(z * m(z.abs()), y.size(-1))
            elif m:
                p = m(y)
            else:
                p = y
            dt = time.perf_counter() - t
        if output:
            AudioLoader.write(Path(output) / (name + ".wav"), p[5])
        rows.append(
            dict(
                model=name,
                seconds=seconds,
                history=hist,
                val_snr=val,
                ms_per_clip=dt * 1000 / len(y),
                rtf=dt * 8000 / y.numel(),
                **AudioQualityEvaluator.evaluate(x, y, p),
                **resources(),
            )
        )
    return rows


def inspect(path):
    x = AudioLoader.load(path)
    return {
        "info": str(sf.info(path)),
        "silence_fraction": (x.abs() < 0.001).float().mean().item(),
    }


def mix(path, output, snr=5, noise="white"):
    return AudioLoader.write(
        output, NoiseMixer.mix(AudioLoader.load(path), snr, noise)[0]
    )


def train(folder, checkpoint, architecture="gru_mask", resume=False, **kw):
    files = sorted((Path(folder) / "clean").glob("*.wav"))
    return EnhancementTrainer(SpeechEnhancer(architecture, "cpu").m).fit(
        *[
            torch.stack([AudioLoader.load(Path(folder) / d / f.name) for f in files])
            for d in ["noisy", "clean"]
        ],
        checkpoint=checkpoint,
        resume=resume,
        **kw,
    )


def enhance(path, output, checkpoint, architecture="gru_mask"):
    return SpeechEnhancer(architecture).load(checkpoint).enhance(path, output)


def stream(path, output, checkpoint, chunk=256):
    m = SpeechEnhancer(device="cpu").load(checkpoint).m
    return AudioLoader.write(
        output, StreamingEnhancer(m).process(AudioLoader.load(path), chunk)
    )


def batch(folder, output, checkpoint, workers=2, architecture="gru_mask"):
    Path(output).mkdir(parents=True, exist_ok=True)

    def process(p):
        try:
            return enhance(
                p, Path(output) / (p.name + ".wav"), checkpoint, architecture
            )
        except Exception as e:
            return str(e)

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(process, Path(folder).glob("*.*")))


from functools import partial

commands = {
    "inspect": inspect,
    "mix": mix,
    "train": train,
    "resume": partial(train, resume=True),
    "stream": stream,
    "enhance": enhance,
    "batch": batch,
    "evaluate": lambda clean, noisy, enhanced: AudioQualityEvaluator.evaluate(
        *map(AudioLoader.load, [clean, noisy, enhanced])
    ),
    "benchmark": benchmark,
}
