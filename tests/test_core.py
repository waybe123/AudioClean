import pytest

from audioclean import *


def test_audio(tmp_path):
    x = torch.randn(800) * 0.1
    p = tmp_path / "a.wav"
    AudioLoader.write(p, x)
    assert len(AudioLoader.load(p, 16000)) == 1600
    with pytest.raises(FileExistsError):
        AudioLoader.write(p, x)
    assert torch.allclose(stft.inverse(stft.transform(x), len(x)), x, atol=1e-6)
    assert torch.allclose(StreamingEnhancer().process(x, 71), x, atol=1e-6)


def test_noise():
    for db in [-5, 0, 5, 10, 20]:
        y, x = NoiseMixer.mix(torch.randn(1000), db)
        assert abs(snr(x, y) - db) < 1e-4
        assert sisdr(x, x * 2) > 60
        for m in (WienerEnhancer(), SpectralSubtraction()):
            assert m(y).isfinite().all()


def test_train(tmp_path):
    x = torch.randn(4, 512)
    for m in [SpectralMaskNetwork(), RecurrentEnhancementNetwork()]:
        for d in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            p = tmp_path / "net"
            h = EnhancementTrainer(m, d).fit(x + 0.1, x, 2, checkpoint=p)
            assert h[0] != h[1]
            m.load_state_dict(load_file(p))
            assert m(torch.ones(1, 65, 3, device=d)).shape == (1, 65, 3)
