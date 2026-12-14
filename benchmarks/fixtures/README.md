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
