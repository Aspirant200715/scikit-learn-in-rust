# Streaming development sample

## Compare two builds in seconds

```sh
cargo xtask streams bench --output target/before.json
# Make the optimization, then:
cargo xtask streams bench --compare target/before.json --require-equivalent --output target/after.json
```

The second command fails if the forecast scores or synthetic drift results
change. For a model experiment, allow scores to move:

```sh
cargo xtask streams bench --eta 0.1 --compare target/before.json
```

The output shows candidate minus baseline errors (negative is better),
labels until recovery, median throughput and median per-trial p50/p95/p99
in nanoseconds. A speed ratio above 1 means more rows per second. The JSON
keeps individual trials and the environment. Use a new output file for each
run, the same checkout settings, machine and repeat count (default seven).
Timing is descriptive; CI checks deterministic forecasts without speed gates.

To review the saved optimization experiment without timing anything:

```sh
cargo xtask streams compare docs/streams/before.json docs/streams/after.json --require-equivalent
```

### One iteration: avoid unused shuffle state

Ordered updates and singleton batches need no permutation. The earlier code
still initialized a 624-word random generator on each call. Compare
[c2095ea](https://github.com/dmoliveira/scikit-learn-in-rust/commit/c2095ea)
to [bd8fe19](https://github.com/dmoliveira/scikit-learn-in-rust/commit/bd8fe19).
Both runs used `--repeats 11`, `RAYON_NUM_THREADS=1`, release builds on one
Apple M5 Pro and the default learning rate 0.05. The first trial was discarded
in each run. [Before](../../docs/streams/before.json) · [After](../../docs/streams/after.json).

| Workload | Median rows/s before → after | Update p99 before → after | Prediction p99 before → after |
|---|---:|---:|---:|
| Sensor loop | 768,819 → 1,392,114 | 1,567 → 335 ns | 42 → 125 ns |
| Seeded load | 724,713 → 1,402,462 | 1,503 → 251 ns | 42 → 125 ns |

Both sets of forecast scores and all 24 drift windows matched exactly.
The prediction p99 increased in these runs. These are separate processes on
a shared machine; a clock tick and OS scheduling matter at this scale.
The nine-hour paced experiment uses the earlier implementation.

**Try a parameter change.** At `--eta 0.1`, recovery took 256 labels instead
of 384. Traffic MAE fell 0.041 vehicles/h, but traffic RMSE rose 0.370 and
bike MAE rose 0.031. A faster recovery is not a universal improvement.

### What each trial measures

- **Sensor loop:** read and check the log once, then measure whole passes
  from fresh models. Count accepted readings. Time includes rejected polls,
  feature construction, delayed labels, scoring, frozen forecasts and
  instrumentation. Only the original issue times inform label eligibility.
  The reported model latencies are new measurements on this build.
- **Seeded load:** generate 32,768 new rows after 512 warm-up labels. Each
  row has two features and a changing target rule. Predict, score and update
  without waiting for a clock or computing a second baseline forecast.
- Both workloads discard a warm-up trial and alternate order. The RSS column
  is process memory sampled at the end of a trial. Percentiles are histogram
  bin ceilings capped at the measured maximum (at most 3.125% rounding).
  Very short predictions approach the resolution of the host clock.

## Inputs

`streams.jsonl` is a fixed 54-minute sample, 21:10–22:03 UTC on 14 December
2026. `cargo xtask streams bench` replays these 126 polls offline, including
the 26 duplicate timestamps. The fixture is deliberately small so a developer
can rerun it often. Repeating it for timing does not add new observations.
There are 23 traffic and 41 bike targets after warm-up. The ten distinct
weather readings exercise delayed updates but are insufficient to score
the frozen comparison. Do not tune on this sample and call it a test set.

The records combine the following observations with our receipt times,
forecasts and telemetry. Data retain their source terms:

- [NOAA / NOS / CO-OPS, The Battery, NY](https://tidesandcurrents.noaa.gov/stationhome.html?id=8518750).
  Selected preliminary air temperatures (°C). US Government material in the
  public domain, supplied as is. [Disclaimer](https://tidesandcurrents.noaa.gov/disclaimers.html).
  Our forecasts are not official NOAA products.
- Source: **Fintraffic / [digitraffic.fi](https://www.digitraffic.fi/en/terms-of-service/)**,
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Sampled
  [Espoo station 20002](https://tie.digitraffic.fi/api/tms/v1/stations/20002/data),
  sensor 5116, converting measurement timestamps to UTC. Five-minute rolling
  vehicle flow expressed in vehicles/hour.
- Contains data under the [Norwegian Licence for Open Government Data 2.0](https://data.norge.no/nlod/no/2.0)
  distributed by [Oslo City Bike](https://oslobysykkel.no/en/open-data/realtime).
  Summed available bikes at installed stations per GBFS snapshot.
