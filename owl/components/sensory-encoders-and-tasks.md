# sensory-encoders-and-tasks

spike-train encoders, stimulus providers, and closed-loop sensorimotor tasks converting continuous signals, text streams, 2d sketches, control arenas, and compact digit shards into sparse afferent spikes.

## state

- stimulus clock, phase sweep state, input channel dimension (`nInput`), and expected target channel dimension (`nOutput`)
- character vocabulary bijections (`char2idx`, `idx2char`) and randomized text corpus window cursors (`TextCrawler`)
- smoothed output firing-rate filters (`RateFilter`, `OutputRateFilter`), adaptive z-score normalization statistics (`mu`, `sigma2`), and sliding-window spike / target accumulators
- interactive 2d canvas stroke buffer (`16 x 16`), procedural foraging and cortical pong arena state, and compact quantized micro-mnist shard buffers (`320` balanced `16 x 16` 4-bit digits in `viewer/micro-mnist.mjs`, `< 56 kb`)

## capabilities

- generate deterministic or phase-jumped continuous functional waveforms (`FunctionalDataset`, `WaveformTask`) and inject calibrated poisson input spike trains into the afferent neuron slice at `INPUT_RATE_HZ`
- tokenize character corpora (`CharacterTokenizer`) and sample fixed-length text sequences (`TextCrawler`) for sequence-driven stimulus experiments [partial: tokenizer and crawler classes compile in `abnn/src/`, while active `ViewDelegate` wires `FunctionalDataset` by default]
- smooth binary output spike vectors through exponential / fir rate filtering and adaptive z-score `tanh` rescaling into `[0, EXPECTED_MAX]`, and auto-calibrate per-output `gain` and `bias` toward target mean firing rates
- encode live user strokes from an interactive 2d drawing pad into both poisson rate-coded and `.sel`-derived first-spike latency-coded afferent bursts
- step closed-loop procedural foraging and cortical pong control arenas where motor population spike counts steer the agent or paddle and collisions emit phasic scalar dopamine rewards or punishments
- stream compact sub-64-kilobyte micro-mnist digit shards over static http for zero-backend classification training without fetching 56 mb raw idx binaries in the browser

## interfaces

exposes:
- `StimulusProvider` (`nextInput`, `nextExpected`, `time`), `FunctionalDataset`, `CharacterTokenizer`, `TextCrawler`, and `RateFilter` in `abnn/src/`
- browser encoder and task modules (`viewer/tasks.mjs` and `viewer/micro-mnist.mjs`) exposing poisson/latency encoders, 2d drawing pad adapter, foraging/pong arenas, waveform benchmark, and streaming micro-mnist loader

depends on:
- [spiking-membrane-and-stdp](spiking-membrane-and-stdp.md) for afferent spike injection, output spike readout, and scalar reward delivery

## invariants

- poisson and latency spike encoders emit spikes strictly within `[0, nInput)` and never mutate hidden or output timestamps directly
- browser tasks never ship or fetch the 56 mb raw `abnn/datasets/mnist/*-ubyte` blobs; the browser digit corpus (`viewer/micro-mnist.mjs`) fits under `64 kb` uncompressed (`< 1 mb` total pages bundle)
