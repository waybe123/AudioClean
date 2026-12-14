"""Download only the public benchmark subset into a new local directory."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen


def fetch(url):
    dest = Path("data") / url.split("/")[-1]
    if not dest.exists():
        with urlopen(url, timeout=20) as response:
            audio = response.read(1000000)
            if audio[:4] != b"RIFF":
                raise ValueError(url)
            dest.write_bytes(audio)


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    urls = [
        "https://raw.githubusercontent.com/Jakobovski/free-spoken-digit-dataset/master/recordings/"
        + str(i)
        + "_"
        + s
        + "_0.wav"
        for s in ["jackson", "nicolas", "theo", "yweweler"]
        for i in range(10)
    ]
    urls += [
        "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-"
        + str(i)
        + "-A-10.wav"
        for i in [17367, 21189, 26222]
    ]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, urls))
