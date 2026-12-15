# Stop with a forecast in flight

## Restart after four hours

The first three files were saved on 15 December 2026 **through scheduled
minute 240**, while measurements for the first two five-minute forecasts
were still in the future. We [posted the predictions](https://github.com/dmoliveira/scikit-learn-in-rust/issues/64#issuecomment-7719618252)
and [checkpoint file hashes](https://github.com/dmoliveira/scikit-learn-in-rust/issues/75#issuecomment-7719637245)
before those answers could qualify. The 563 complete polls through that
minute have SHA-256 `b8742fcbf862e4e4c222c759cee4a381d34407729104597c37103c8f7c032f7d`.

| State | Accepted rows | Pending | File bytes | Forecast |
|---|---:|---:|---:|---|
| [Weather](weather.json) | 40 | 3 | 2,764 | Three six-minute ticks ahead |
| [Traffic](traffic.json) | 161 | 4 | 2,043 | 300–390 seconds, score from row 161 |
| [Bikes](bikes.json) | 241 | 6 | 2,382 | 300–390 seconds, score from row 241 |

These are **trained states**, not the [observation-only CSVs](../series/).
The files contain derived forecasts, scales, aggregates and the last
observations still waiting for answers. The two transportation files
use the separate offline warning experiment. Weather uses the original
three-tick rule.

To reproduce the original states, export the same prefix. The final
minute is inclusive. `target/first/sources.json` will show the hash
above under `prefix_events_sha256` even when using the full archive.

```sh
cargo xtask streams series docs/streams/capture --through-minute 240 --output target/first
cargo ml forecast target/first/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --lead 300000 390000 --score-from-row 161 --save target/first/traffic.json
cargo ml forecast target/first/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000 --lead 300000 390000 --score-from-row 241 --save target/first/bikes.json
cargo ml forecast target/first/weather.csv --target air_temperature_c --level-scale 50 --change-scale 1 --time measured_ms --issued issued_ms --interval 360000 --steps 3 --save target/first/weather.json
```

Sources for all checkpoints on this page:

- NOAA / NOS / CO-OPS, The Battery station 8518750. [Preliminary air temperature data](https://tidesandcurrents.noaa.gov/disclaimers.html), US public domain, supplied as is.
- Source: Fintraffic / [digitraffic.fi](https://www.digitraffic.fi/en/terms-of-service/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Five-minute flow at Espoo station 20002, sensor 5116.
- Oslo City Bike, [Norwegian Licence for Open Government Data 2.0](https://data.norge.no/nlod/no/2.0). Available bikes summed across installed stations.

To resume, export **only** the observations from minute 241 onward.
Check `earlier_observations` in `target/next/sources.json` against the
accepted row counts above. Repeat the saved policy:

```sh
cargo xtask streams series docs/streams/capture --from-minute 241 --output target/next
cargo ml forecast target/next/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --lead 300000 390000 --score-from-row 161 --resume docs/streams/checkpoints/traffic.json --trace target/later-answers.csv
cargo ml forecast target/next/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000 --lead 300000 390000 --score-from-row 241 --resume docs/streams/checkpoints/bikes.json
cargo ml forecast target/next/weather.csv --target air_temperature_c --level-scale 50 --change-scale 1 --time measured_ms --issued issued_ms --interval 360000 --steps 3 --resume docs/streams/checkpoints/weather.json
```

Read `issue_row` and `answer_row` in the full CSV, starting at 1 after
the header. An issue row can precede the restart. To keep learning,
replace `--trace target/later-answers.csv` with `--save target/next.json`.
Use a new output path each time.

Look up `161,165` in the traffic trace. The original issue time was
`1797297016070` ms. Row 164 was measured 214.930 seconds later, too
soon. Row 165 was measured 339.930 seconds later. The answer was **84**
vehicles/hour, above all three forecasts: online 31.541, frozen 24.733
and last reading 36. The next bike reading that qualified for issue
241 was row 247, measured 357.653 seconds later. It showed 1,048 bikes.
These are two worked examples, not a comparison of overall performance.

`cargo test --locked -p sklearn-cli --test stream_series -- --nocapture`
checks the posted hashes, recreates the saved states from the first
four hours and compares a resumed process with one reading the full CSV.
It compares both the reports and the serialized states, including
questions *still* waiting at the end.

## Restart with three different radii

The [weather band checkpoint](weather-bands.json) has 53 NOAA readings
through scheduled minute 318. It contains two histories of the latest 19
errors and three pending predictions. We [posted the radii](https://github.com/dmoliveira/scikit-learn-in-rust/issues/90#issuecomment-7721189070)
before receiving the first answer. These forecasts were reconstructed
offline at the original issue clocks. The 745 polls in this prefix have
SHA-256 `b1cc9cc57879172ceeab7c2fc618676037e2114520013214da985511ba82a91e`.
The 2,735-byte file has SHA-256 `871c23c84cc001a3881e4d2f13a1d230afa43cf3fd81c36be16871dc153456fc`.

| Issue → answer | Earlier errors | Online °C | Fixed radius | Rolling radius |
|---|---:|---:|---:|---:|
| 51 → 54 | 34 | 15.192695 | 0.492827 | 0.482001 |
| 52 → 55 | 35 | 15.411033 | 0.492827 | 0.417231 |
| 53 → 56 | 36 | 15.194321 | 0.492827 | 0.346144 |

```sh
cargo xtask streams series docs/streams/capture --through-minute 318 --output target/before-bands
cargo ml forecast target/before-bands/weather.csv --target air_temperature_c --level-scale 50 --change-scale 1 --time measured_ms --issued issued_ms --interval 360000 --steps 3 --bands --score-from-row 51 --save target/before-bands/weather-bands.json
cargo xtask streams series docs/streams/capture --from-minute 319 --output target/after-bands
cargo ml forecast target/after-bands/weather.csv --target air_temperature_c --level-scale 50 --change-scale 1 --time measured_ms --issued issued_ms --interval 360000 --steps 3 --bands --score-from-row 51 --resume docs/streams/checkpoints/weather-bands.json --trace target/weather-bands.csv
```

The first resumed row is 54. It brought **15.4 °C**, measured 284.731 s
after issue 51 but received 1,079.864 s after issue. The absolute error
was 0.207305. The trace shows full widths of 0.985654 and **0.964002**:
both bands covered the reading. Using the newest rolling radius at restart
would have produced a width of 0.692288. That would give question 51 the
benefit of two more answers than were available when it was asked.
