# Model preset speed: 20-document pilot

Measured on 4 December 2026 from an Apple M5 Pro Mac with 24 GiB of unified memory and Ollama 0.40.21. One run, seed 42, on 20 public 20 Newsgroups posts: five each from computer graphics, cars, baseball, and space. No quality or calibration comparison was performed.

| Preset | Generate questions (s) | Embed 8 questions (s) | Decision warm-up (s) | Score 20 posts (s) | Posts/s | Median per post (ms) | Approx. total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenAI | 15.14 | 0.78 | 0.27 | 6.25 | 3.20 | 324 | 22.44 |
| OpenRouter | 20.13 | 0.85 | 0.25 | 5.69 | 3.51 | 221 | 26.93 |
| Ollama | 6.55 | 0.19 | 0.66 | 2.94 | 6.80 | 143 | 10.35 |

Each preset generated four valid questions from the same eight separate examples. Embedding and scoring used an identical, fixed bank of eight questions so every preset did the same work. Scoring used one request per post, one worker, one excluded warm-up post, and no application cache. All 160 timed document–question pairs per preset returned probability distributions. The approximate total is the sum of these separately timed stages; it does not include iteration, clustering, or a full notebook run.

The local preset was fastest in this pilot. Its scoring throughput was about 1.9× OpenRouter and 2.1× OpenAI. These are client wall-clock timings, so server load, model residency, network conditions, document length, and concurrency can change the ranking. The pilot does not establish equal feature quality.

## Reproduce

Use the prepared all-class sample with 20 posts per class, and the literal presets in notebook 00:

```sh
python -m experiments.news20.benchmark_models --cache <prepared-news20-cache> --run
```

Omit `--run` to inspect the plan without sending posts. The script saves detailed timings under `runs/`.

## Kev 9B follow-up

The same sample, Gemma generator, Qwen embedder, fixed question bank, and single-worker settings were rerun with Kev 9B as the only model change. The preset now selects Kev 9B; Kev 0.8B remains an override for fast runs.

| Ollama scorer | Score 20 posts (s) | Posts/s | Median per post (ms) | Approx. total (s) |
| --- | ---: | ---: | ---: | ---: |
| `kev:0.8b-mxfp8` | 2.94 | 6.80 | 143 | 10.35 |
| `kev:9b-nvfp4` | 16.86 | 1.19 | 828 | 25.47 |

Kev 9B took 5.7× as long to score as Kev 0.8B, with no refusals in the pilot. Its median latency was 0.83 seconds per post after warm-up. It ran on the GPU with about 11 GB resident according to Ollama. This is usable for a small pilot; use the 0.8B override for fast iteration unless a quality test shows that 9B merits the extra time.
