# Vision Assist v2

Wearable assistive navigation for blind and partially sighted pedestrians. One
camera becomes continuous spatial audio and selective speech, entirely
on-device — no network at inference, no subscription, no server.

It **augments a white cane rather than replacing one.** The cane finds
obstacles at ground level about a step ahead; this finds what the cane cannot —
descending stairways before the edge, head-height obstructions, doorways, and
vehicles approaching at an angle.

B.Tech capstone, MIT-WPU School of CET.

---

## What it does

Three neural networks share one mobile accelerator inside a hard latency
budget:

| Stage | Model | Input | Backend | Cost | Rate |
|---|---|---|---|---|---|
| Obstacles | YOLOv8n (COCO-80) | 416², fp16 | GPU | 36 ms | every frame |
| Depth | MiDaS-small | 256², fp32 | GPU | 51 ms | every 4th |
| Surface, doors, stairs | SegFormer-B0 (ADE20K-150) | 384×288, fp32 | CPU | 304 ms | every 8th |

Distance reaches the ear as **click repetition rate**, bearing as
constant-power stereo panning, and speech is spent only on what a click cannot
carry — *"door ahead, 2 metres"*, *"person on your left, 3 metres"*, *"uneven
ground ahead"*.

### Measured on a Galaxy Z Flip 7 (Exynos 2500)

| | |
|---|---|
| Sustained throughput | **9.70 fps** |
| Glass-to-audio, p50 / p95 | **191 ms / 489 ms** |
| Distance error (median) | **3–6%** |
| Sustained operation | 108% of initial throughput over 15 min |
| Cue precision / recall / F1 | **100% / 85.6% / 92.2%** |

The 250 ms latency target is met at the median and missed at the 95th
percentile; segmentation at 304 ms dominates the tail. Both figures are
reported because the tail is the safety-relevant one.

### Metric distance from a single camera

The piece that is not an off-the-shelf model. Monocular depth networks return
*relative* inverse depth — correctly ordered, but carrying no unit, and
"nearer than the wall" does not tell anyone when to stop walking.

For a camera of known height `h`, pitch and field of view, a ground pixel at
image row `v` lies at `Z = h·f / (v − v₀)`, with `f = 0.5 / tan(θ/2)`. So every
walkable pixel below the horizon has a distance known from the mount geometry
alone. Pairing that with the network's relative depth at the same pixel and
fitting `1/Z = α·d + β` by least squares recovers metric scale for the whole
frame — from one frame, with no reference object and nothing for the user to
stand next to, which matters because the person calibrating usually cannot see.

The fit is rejected if `α` is non-physical, if fewer than 200 ground samples
are available, or if median error exceeds 20%. A rejected fit means the device
reports no distance rather than a wrong one.

The same fitted plane then predicts what a flat floor must measure at every
row, so steps, kerbs and broken paving fall out of the residual with no model
trained for them.

---

## Running it

### On a laptop, with no device and no models

The whole fusion and audio pipeline is platform-independent and runs on the
JVM. This needs no Android SDK, no phone and no model weights.

```bash
brew install openjdk@17 kotlin
```

```bash
./build.sh verify
```

42 scenario checks, each tagged with the requirement it verifies.

```bash
./build.sh accuracy
```

Precision, recall and F1 against scenario ground truth, with every miss
attributed to the gate that caused it.

```bash
./build.sh timing
```

Where the clicks actually land in the rendered audio buffer — a rhythm cannot
be verified by asserting on the parameters that produced it.

```bash
./build.sh demo mixed
```

A full trace of one scenario. Scenarios: `clear`, `pedestrian`, `overhead`,
`market`, `mixed`.

### On an Android device

**Model weights are not in this repository.** They are large and fully
reproducible from the conversion pipeline, so the scripts are tracked and
their output is not. Build them first:

```bash
python -m research.convert.export --all
```

```bash
python -m research.convert.to_tflite --all
```

```bash
python -m research.compression.build_variants --all
```

That produces `models/tflite/*.tflite`. Each step is numerically validated
against the one before it, so a conversion cannot silently change a model.

Then provision a device in one command — ABI and API check, build, install,
model push with size verification, and permissions:

```bash
./scripts/setup-device.sh --live
```

Requires `adb` on the path, USB debugging enabled, and a data cable. Models go
to app-private external storage and survive reinstalls, so this runs once per
device.

Without `--live` it installs only; `--run` launches the on-device model check
instead, which runs all three models against a host-computed reference so a
device-side regression cannot hide behind a working host pipeline.

### Minimum versions

JDK 17 · Kotlin 2.4 · Android SDK with API 34 · minSdk 29 (Android 10) ·
TensorFlow Lite 2.16.1 · Python 3.10+ for the conversion and benchmark code.

---

## Layout

```
core/        the system: pipeline, fusion, audio policy, domain types
androidApp/  camera, TFLite, AudioTrack, TTS, UI
sim/         synthetic scenes, scenario checks, accuracy and timing harnesses
piApp/       Raspberry Pi benchmark entry point
research/    model export, quantisation, benchmark harness, Pareto analysis
config/      named profiles — model variant, backend and rates per device
scripts/     device provisioning and the stability harness
```

`core` is a plain JVM module with **no Android plugin applied**. That is not an
oversight — Android APIs are not on its compile classpath, so fusion and audio
policy physically cannot depend on them. It is what makes the same source run
on a laptop, a phone and a Pi, and it is enforced by the build rather than by
discipline.

The seam between `core` and any platform is
`core/perception/PerceptionSpi.kt` — three interfaces plus an accelerator
arbiter. Swapping YOLOv8n for something else, or TFLite for another runtime, is
a new implementation behind those interfaces and nothing else changes.

### Worth reading first

- `core/NavigationPipeline.kt` — the per-frame loop, about 280 lines, and the
  whole system in miniature.
- `core/config/DepthCalibrator.kt` — the ground-plane fit described above.
- `core/fusion/RiskModel.kt` — where the product principles become arithmetic.
- `androidApp/perception/TfLiteModels.kt` — the priority arbiter that keeps the
  detector from queueing behind the slower models.

---

## Engineering findings

Four results that generalise past this project, each reproducible from the
code here.

**The bottleneck was post-processing, not inference.** The ADE20K segmenter
measured 212 ms of inference and 2,738 ms end to end. The argmax was reading
logits one at a time out of a direct buffer — 512 × 384 × 150 is 29.5 million
bounds-checked single-element reads per frame. Bulk row reads took it to
383 ms. The tell was that the 19-class and 150-class segmenters timed
*identically*, which is impossible if the model dominates. A benchmark that
times `interpreter.run` alone cannot see any of this, and most published mobile
inference figures do exactly that.

**TFLite's GPU compatibility list gives false negatives.** It refuses the
Xclipse 950 because the list shipped in 2.16.1 predates the GPU — an allowlist
is a claim about the past. Attempting the delegate anyway and letting the
interpreter refuse what it genuinely cannot run took depth from 181 ms to
84 ms.

**NNAPI is effectively dead on current Android.** Deprecated from API 35, and
on an API 37 device it either fails to apply or reports itself attached while
being slower than CPU — 1,515 ms against 329 ms p95 on segmentation. XNNPACK
plus the GPU delegate is the whole accelerator story now.

**The optimisation levers interact, so sweeping them one at a time finds
nothing.** The GPU refuses the fp32 detector graph at any input size, and fp16
on CPU is *slower* than fp32 because weights are dequantised per inference.
Either lever alone makes things worse. Together — fp16 at 416 on the GPU — the
detector goes from 197 ms to 20 ms.

---

## Limitations

Stated here rather than discovered later.

- **No user study.** Every human-factors claim is an argument, not a
  measurement — including the 15° bearing figure, which describes what the
  pipeline computes rather than what a listener perceives.
- **The p95 latency tail misses its 250 ms requirement** at 489 ms.
- **Spatialisation is amplitude panning, not binaural.** No HRTF, no
  elevation, no front-back distinction.
- **Monocular depth with a single-plane calibration.** Roughly 20% worst-case
  error, and a slope reads as a persistent step — which is why the analyser
  rejects a globally biased plane rather than reporting it.
- **Corridor recall is 87.2% against a 90% requirement.** Attributable rather
  than diffuse: of 79 missed cues, 51 are the three-cue concurrency cap, 23 the
  three-frame confirmation window, 5 the confidence and risk gates. Raising the
  cap to four satisfies the requirement, but whether a listener can follow four
  simultaneous click trains is itself unmeasured.
- **Detection accuracy of the perception models is not characterised.** That
  needs labelled footage this project did not collect; the figures above grade
  fusion and cue policy against synthetic ground truth.
- **The wearable is specified and costed, not built.** All results come from a
  handheld phone.

---

## Privacy and safety

No network communication at inference — nothing leaves the device, which is a
privacy property and also why it works underground. No image or video is ever
written to storage. The microphone is reduced to a single ambient loudness
value and the audio discarded.

Output is capped at **85 dB SPL**, enforced in the gain controller and
identical across every profile, so a battery-saving mode cannot trade hearing
safety for runtime. Open-ear audio is specified so the traffic, voices and echo
cues a blind pedestrian already relies on are not occluded.

---

## Licence and attribution

The models are used as pre-trained and were not retrained here: **YOLOv8n**
(Ultralytics, COCO), **MiDaS-small** (Intel ISL), **SegFormer-B0** (NVIDIA,
fine-tuned on ADE20K). Each carries its own licence — check the upstream model
cards before redistributing weights or using this commercially.
