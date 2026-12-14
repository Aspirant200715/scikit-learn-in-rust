//! Labeled, headerless Criteo DAC `train.txt`, in source order.
use anyhow::{Context, Error, Result, bail, ensure};
use sklearn_rust::feature_extraction::FeatureHasher;
use std::io::{BufRead, BufReader, Read};

const NUMERIC: usize = 13;
const CATEGORICAL: usize = 26;
const MAX_ROW_BYTES: u64 = 1024;

/// Missing fields contribute nothing. C1..C26 share the signed hash space;
/// I1..I13 follow it, scaled by signed log1p / 10 and clipped to [-1, 1].
pub(super) fn scan(
    input: impl Read,
    width: usize,
    mut emit: impl FnMut(u8, &[(usize, f64)]) -> Result<()>,
) -> Result<()> {
    ensure!(
        width > 0 && width.checked_add(NUMERIC).is_some(),
        "invalid Criteo hash width"
    );
    let mut input = BufReader::new(input);
    let mut line = String::new();
    let hasher = FeatureHasher(width);
    let prefixes: [String; CATEGORICAL] = std::array::from_fn(|i| format!("C{}=", i + 1));
    let mut key = String::with_capacity(12);
    let mut row = Vec::with_capacity(NUMERIC + CATEGORICAL);
    let mut n = 0_usize;
    loop {
        line.clear();
        // Limit the read itself, even if the rest of the stream has no newline.
        let bytes = input
            .by_ref()
            .take(MAX_ROW_BYTES + 1)
            .read_line(&mut line)?;
        if bytes == 0 {
            ensure!(n > 0, "empty Criteo input");
            return Ok(());
        }
        n += 1;
        ensure!(bytes as u64 <= MAX_ROW_BYTES, "oversized Criteo row {n}");
        let text = line
            .strip_suffix("\r\n")
            .or_else(|| line.strip_suffix('\n'))
            .unwrap_or(&line);
        let mut fields = text.split('\t');
        let label = match fields.next() {
            Some("0") => 0,
            Some("1") => 1,
            _ => bail!("invalid Criteo label on row {n}"),
        };
        let mut next = || {
            fields
                .next()
                .with_context(|| format!("short Criteo row {n}"))
        };
        let mut numeric = [0.; NUMERIC];
        for value in &mut numeric {
            let field = next()?;
            if !field.is_empty() {
                let x = field
                    .parse::<i64>()
                    .with_context(|| format!("invalid integer on Criteo row {n}"))?
                    as f64;
                *value = x.abs().ln_1p().min(10.).copysign(x) / 10.;
            }
        }
        row.clear();
        for prefix in &prefixes {
            let field = next()?;
            if field.is_empty() {
                continue;
            }
            ensure!(
                field.len() == 8 && field.bytes().all(|b| b.is_ascii_hexdigit()),
                "invalid category on Criteo row {n}"
            );
            key.clear();
            key.push_str(prefix);
            key.push_str(field);
            row.push(hasher.signed_hash(&key).map_err(Error::msg)?);
        }
        ensure!(fields.next().is_none(), "extra fields on Criteo row {n}");
        row.sort_unstable_by_key(|&(col, _)| col);
        row.dedup_by(|later, first| {
            if later.0 != first.0 {
                return false;
            }
            first.1 += later.1;
            true
        });
        row.retain(|&(_, value)| value != 0.);
        for (i, value) in numeric.into_iter().enumerate() {
            if value != 0. {
                row.push((width + i, value));
            }
        }
        emit(label, &row)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sklearn_rust::feature_extraction::Record;

    fn example() -> [&'static str; 40] {
        let mut fields = [""; 40];
        fields[0] = "1";
        fields
    }

    #[test]
    fn streams_signed_counts_and_missing_fields_in_order() -> Result<()> {
        let mut fields = example();
        fields[0] = "0";
        fields[1] = "-3";
        fields[2] = "0";
        fields[4] = "1";
        fields[13] = "1000000";
        let text = format!("{}\r\n{}", fields.join("\t"), example().join("\t"));
        let (a, b) = text.as_bytes().split_at(3);
        let mut rows = Vec::new();
        scan(a.chain(b), 17, |label, row| {
            rows.push((label, row.to_vec()));
            Ok(())
        })?;
        assert_eq!(
            rows,
            [
                (
                    0,
                    vec![
                        (17, -3_f64.ln_1p() / 10.),
                        (20, 1_f64.ln_1p() / 10.),
                        (29, 1.)
                    ]
                ),
                (1, vec![]),
            ]
        );
        Ok(())
    }

    #[test]
    fn signed_collisions_match_dense_feature_hasher() -> Result<()> {
        let mut fields = example();
        fields[14..].fill("0000000a");
        fields[13] = "-1000000";
        let record: Record = (1..=26).map(|i| (format!("C{i}=0000000a"), 1.)).collect();
        for width in [1, 7, 101] {
            let dense = FeatureHasher(width)
                .transform(std::slice::from_ref(&record))
                .unwrap();
            let mut expected: Vec<_> = dense
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, v)| v != 0.)
                .collect();
            expected.push((width + 12, -1.));
            scan(fields.join("\t").as_bytes(), width, |_, row| {
                assert_eq!(row, expected);
                Ok(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn same_signs_add_and_opposite_signs_cancel_without_an_explicit_zero() -> Result<()> {
        let mut fields = example();
        fields[14] = "00000000";
        fields[15] = "00000000";
        let same = fields.join("\t");
        fields[15] = "00000001";
        let text = format!("{same}\n{}", fields.join("\t"));
        let mut rows = Vec::new();
        scan(text.as_bytes(), 1, |_, row| {
            rows.push(row.to_vec());
            Ok(())
        })?;
        assert_eq!(rows, [vec![(0, -2.)], vec![]]);
        Ok(())
    }

    #[test]
    fn rejects_empty_partial_and_malformed_rows_before_emitting() {
        let good = example().join("\t");
        for bad in ["", "\n", &good[..good.len() - 1], &format!("{good}\t")] {
            assert!(scan(bad.as_bytes(), 8, |_, _| unreachable!()).is_err());
        }
        for (i, value) in [
            (0, ""),
            (0, "2"),
            (1, "NaN"),
            (13, "-inf"),
            (2, "1.5"),
            (14, "0000000z"),
            (39, "abcd"),
        ] {
            let mut fields = example();
            fields[i] = value;
            let text = format!("{good}\n{}", fields.join("\t"));
            let mut seen = 0;
            assert!(
                scan(text.as_bytes(), 8, |_, _| {
                    seen += 1;
                    Ok(())
                })
                .is_err()
            );
            assert_eq!(seen, 1);
        }
    }

    #[test]
    fn bounds_bad_input_and_stops_on_callback_failure() {
        let mut long = std::io::repeat(b'1').take(1 << 20);
        assert!(scan(&mut long, 8, |_, _| unreachable!()).is_err());
        assert!(long.limit() > 0);
        let good = example().join("\t");
        assert!(FeatureHasher(0).signed_hash("C1=00000000").is_err());
        for width in [0, usize::MAX] {
            assert!(scan(good.as_bytes(), width, |_, _| unreachable!()).is_err());
        }
        let text = format!("{good}\ninvalid");
        let err = scan(text.as_bytes(), 8, |_, _| bail!("stop")).unwrap_err();
        assert_eq!(err.to_string(), "stop");
    }
}
