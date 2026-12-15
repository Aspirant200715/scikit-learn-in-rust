# Stop with a forecast in flight

These three files were saved on 15 December 2026 **through scheduled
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
