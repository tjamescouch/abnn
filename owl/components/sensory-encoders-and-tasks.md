# sensory-encoders-and-tasks

spike-train encoders, stimulus providers, and closed-loop sensorimotor tasks converting continuous signals, text streams, 2d sketches, control arenas, and compact digit shards into sparse afferent spikes.

## state

- stimulus clock, phase sweep state, input channel dimension (`nInput`), and expected target channel dimension (`nOutput`)
- character vocabulary bijections (`char2idx`, `idx2char`) and randomized text corpus window cursors (`TextCrawler`)
- smoothed output firing-rate filters (`RateFilter`), adaptive z-score normalization statistics (`mu`, `sigma2`), and sliding-window spike / target accumulators
- interactive 2d canvas stroke buffer, procedural foraging and pong arena state, and compact quantized micro-mnist shard buffers [not-implemented: webgpu browser spiking workbench]

## capabilities

- generate deterministic or phase-jumped continuous functional waveforms (`FunctionalDataset`) and inject calibrated poisson input spike trains into the afferent neuron slice at `INPUT_RATE_HZ`
- tokenize character corpora (`CharacterTokenizer`) and sample fixed-length text sequences (`TextCrawler`) for sequence-driven stimulus experiments [partial: tokenizer and crawler classes compile in `abnn/src/`, while active `ViewDelegate` wires `FunctionalDataset` by default]
- smooth binary output spike vectors through exponential / fir rate filtering and adaptive z-score `tanh` rescaling into `[0, EXPECTED_MAX]`, and auto-calibrate per-output `gain` and `bias` toward target mean firing rates
- encode live user strokes from an interactive 2d drawing pad into both poisson rate-coded and first-spike latency-coded afferent bursts [not-implemented: webgpu browser spiking workbench]
- step closed-loop procedural foraging and pong control arenas where motor population spike counts steer the agent or paddle and collisions emit phasic scalar dopamine rewards or punishments [not-implemented: webgpu browser spiking workbench]
- stream compact sub-megabyte micro-mnist digit shards over static http for zero-backend classification training without fetching 56 mb raw idx binaries in the browser [not-implemented: webgpu browser spiking workbench]

## interfaces

exposes:
- `StimulusProvider` (`nextInput`, `nextExpected`, `time`), `FunctionalDataset`, `CharacterTokenizer`, `TextCrawler`, and `RateFilter` in `abnn/src/`
- browser encoder and task module (`viewer/tasks.mjs`) exposing poisson/latency encoders, 2d drawing pad adapter, foraging/pong arenas, and streaming micro-mnist loader [not-implemented: webgpu browser spiking workbench]

depends on:
- [spiking-membrane-and-stdp](spiking-membrane-and-stdp.md) for afferent spike injection, output spike readout, and scalar reward delivery

## invariants

- poisson and latency spike encoders emit spikes strictly within `[0, nInput)` and never mutate hidden or output timestamps directly
- browser tasks never ship or fetch the 56 mb raw `abnn/datasets/mnist/*-ubyte` blobs; any browser digit corpus fits under `1 mb` gzipped [not-implemented: webgpu browser spiking workbench]
