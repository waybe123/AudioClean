# Public interfaces

## resources

`resources()`




## main

`main()`




## AudioLoader

`AudioLoader()`




## STFTProcessor

`STFTProcessor(n_fft=128, hop=32)`


- `transform(self, x)`
- `inverse(self, z, length)`

## NoiseMixer

`NoiseMixer()`




## SpectralSubtraction

`SpectralSubtraction()`


- `mask(self, a, n)`

## WienerEnhancer

`WienerEnhancer()`


- `mask(self, a, n)`

## filter_audio

`filter_audio(x, low=80, high=3600, notch=50, gate=0.0, rate=8000)`




## SpectralMaskNetwork

`SpectralMaskNetwork(hidden=12, depth=2)`


- `forward(self, a)`

## RecurrentEnhancementNetwork

`RecurrentEnhancementNetwork(hidden=48)`


- `step(self, a, state=None)`
- `forward(self, a)`

## snr

`snr(x, y)`




## sisdr

`sisdr(x, y)`




## EnhancementTrainer

`EnhancementTrainer(model, device='cpu')`


- `fit(self, noisy, clean, epochs=12, loss='ratio', checkpoint=None, resume=False, amp=False, batch=8)`

## StreamingEnhancer

`StreamingEnhancer(model=None)`

128 sample causal frames at 8 kHz. Flush by feeding 128 zeros.
- `reset(self)`
- `push(self, x)`
- `process(self, x, chunk=256)`

## SpeechEnhancer

`SpeechEnhancer(architecture='gru_mask', device='auto')`


- `load(self, path)`
- `enhance(self, path, output)`

## AudioQualityEvaluator

`AudioQualityEvaluator()`




## pairs

`pairs(root, speakers, rain, samples=4096)`




## benchmark

`benchmark(seed=42, root='data', epochs=15, output=None)`




## inspect

`inspect(path)`




## mix

`mix(path, output, snr=5, noise='white')`




## train

`train(folder, checkpoint, architecture='gru_mask', resume=False, **kw)`




## enhance

`enhance(path, output, checkpoint, architecture='gru_mask')`




## stream

`stream(path, output, checkpoint, chunk=256)`




## batch

`batch(folder, output, checkpoint, workers=2, architecture='gru_mask')`


