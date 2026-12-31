# sensory-encoders-and-tasks

spike-train encoders, stimulus generators, and closed-loop sensorimotor arenas converting continuous waveforms, 2d sketches, control observations, and compact digit shards into sparse afferent spikes.

## state

- stimulus clock, phase sweep cursor, afferent channel count, and readout channel count
- smoothed readout firing-rate filters, adaptive z-score normalization statistics, and sliding-window spike and target accumulators
- interactive `16 x 16` `2`D drawing pad buffer, closed-loop Cortical Pong and `2`D chemotactic foraging arena state, and quantized micro-MNIST digit buffer (`320` balanced `16 x 16` 4-bit digits, `< 56 KB`)

## capabilities

- encode live pointer strokes from the `16 x 16` `2`D drawing pad into both Poisson rate-coded and `.sel`-derived first-spike latency-coded afferent bursts
- step closed-loop Cortical Pong and `2`D chemotactic foraging arenas where motor population spike counts steer the paddle or agent using policy-invariant potential-based progress shaping (`|e_y(t)| - |e_y(t+1)|` on ball approach) and emit phasic `+REWARD` or `-PUNISH` dopamine pulses on intercepts, misses, nutrient beacons, or hazards
- stream compact sub-`64 KB` micro-MNIST digit shards over static HTTP for client-side classification conditioning without loading `56 MB` raw IDX binaries
- generate deterministic or phase-jumped continuous sinusoid waveforms and smooth binary readout spikes through exponential rate filtering and adaptive z-score rescaling
- run the native C++ desktop `FunctionalDataset` MNIST/waveform harness and character sequence crawlers (`abnn/src/`) [deprecated: superseded by zero-backend .sel-to-WebGPU spiking arena]

## interfaces

exposes:
- browser spike encoders and closed-loop task modules (`viewer/tasks.mjs` and `viewer/micro-mnist.mjs`) for Cortical Pong, `2`D drawing pad, `2`D foraging, phase-shifted waveforms, and micro-MNIST streaming

depends on:
- [spiking-membrane-and-stdp](spiking-membrane-and-stdp.md) for afferent spike injection, readout spike counting, and scalar dopamine delivery

## invariants

- Poisson and first-spike latency encoders emit spikes strictly within the afferent neuron slice and never mutate hidden or readout timestamps directly
- browser tasks never ship or fetch the `56 MB` raw `abnn/datasets/mnist/*-ubyte` blobs; the browser digit shard fits under `64 KB` uncompressed (`< 1 MB` total Pages bundle)
