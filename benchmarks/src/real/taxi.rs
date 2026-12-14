//! NYC TLC yellow trips: only local pickup time and origin enter the model.
use super::{Prepared, Targets};
use crate::cache::TAXI;
use anyhow::{Context, Result, ensure};
use parquet::{
    basic::{LogicalType, TimeUnit, Type},
    column::reader::{ColumnReader, ColumnReaderImpl},
    data_type::DataType,
    file::reader::{FileReader, SerializedFileReader},
};
use sklearn_bench::{BATCH_ROWS, Case, Job};
use sklearn_rust::Vector;
use std::{
    fs::File,
    io::{BufWriter, Write},
};

const MINUTE: i64 = 60_000_000;
const HOUR: i64 = 60 * MINUTE;
const DAY: i64 = 24 * HOUR;
// Local timestamps without timezone, relative to a Monday (Jan 1, 2024).
const JAN: i64 = 1_704_067_200_000_000;
const MAR: i64 = JAN + 60 * DAY;
const MONTHS: [i64; 4] = [JAN, JAN + 31 * DAY, MAR, MAR + 31 * DAY];
const SPRING_FORWARD: i64 = MAR + 9 * DAY + 2 * HOUR;
const ROWS: [usize; 3] = [2_964_624, 3_007_526, 3_582_628];

fn features(pickup: i64, zone: i32) -> [f64; 13] {
    let day = (pickup - JAN) / DAY;
    let time = (pickup % DAY) as f64 * std::f64::consts::TAU / DAY as f64;
    let mut x = [0.; 13];
    (x[0], x[1]) = time.sin_cos();
    (x[2], x[3]) = (2. * time).sin_cos();
    let weekday = (day % 7) as usize;
    if weekday > 0 {
        x[3 + weekday] = 1.;
    }
    for (value, airport) in x[10..].iter_mut().zip([1, 132, 138]) {
        *value = f64::from(zone == airport);
    }
    x
}

fn trip(month: usize, pickup: i64, dropoff: i64, zone: i32) -> Option<([f64; 13], f64)> {
    let elapsed = dropoff.checked_sub(pickup)?;
    if !(MONTHS[month]..MONTHS[month + 1]).contains(&pickup)
        || !(1..=263).contains(&zone)
        || !(MINUTE..=120 * MINUTE).contains(&elapsed)
        // A training target must already be observable at the March cutoff.
        || (month < 2 && dropoff >= MAR)
        || (pickup < SPRING_FORWARD + HOUR && dropoff >= SPRING_FORWARD)
    {
        return None;
    }
    Some((features(pickup, zone), elapsed as f64 / MINUTE as f64))
}

// Nullable columns store only the present values. Restore nulls separately
// for each column before zipping; otherwise one missing time shifts every ID.
fn batch<T: DataType>(reader: &mut ColumnReaderImpl<T>, n: usize) -> Result<Vec<Option<T::T>>> {
    let mut levels = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n);
    let (rows, count, _) = reader.read_records(n, Some(&mut levels), None, &mut values)?;
    ensure!(
        rows == n && levels.len() == n && levels.iter().filter(|&&d| d == 1).count() == count,
        "incomplete taxi column"
    );
    let mut values = values.into_iter();
    Ok(levels
        .into_iter()
        .map(|d| if d == 1 { values.next() } else { None })
        .collect())
}

fn scan(
    reader: &impl FileReader,
    month: usize,
    expected: usize,
    mut emit: impl FnMut([f64; 13], f64) -> Result<()>,
) -> Result<()> {
    let schema = reader.metadata().file_metadata().schema_descr();
    let col = |name: &str, physical, logical: Option<LogicalType>| -> Result<usize> {
        let i = schema
            .columns()
            .iter()
            .position(|c| c.path().string() == name)
            .with_context(|| format!("missing taxi field {name}"))?;
        let c = schema.column(i);
        ensure!(
            c.max_def_level() == 1
                && c.max_rep_level() == 0
                && c.physical_type() == physical
                && c.logical_type_ref() == logical.as_ref(),
            "unexpected taxi schema for {name}"
        );
        Ok(i)
    };
    let timestamp = Some(LogicalType::timestamp(false, TimeUnit::MICROS));
    let pickup = col("tpep_pickup_datetime", Type::INT64, timestamp.clone())?;
    let dropoff = col("tpep_dropoff_datetime", Type::INT64, timestamp)?;
    let zone = col("PULocationID", Type::INT32, None)?;
    let mut seen = 0;
    for i in 0..reader.num_row_groups() {
        let group = reader.get_row_group(i)?;
        let ColumnReader::Int64ColumnReader(mut start) = group.get_column_reader(pickup)? else {
            anyhow::bail!("invalid pickup time type")
        };
        let ColumnReader::Int64ColumnReader(mut end) = group.get_column_reader(dropoff)? else {
            anyhow::bail!("invalid dropoff time type")
        };
        let ColumnReader::Int32ColumnReader(mut origin) = group.get_column_reader(zone)? else {
            anyhow::bail!("invalid pickup zone type")
        };
        let rows = usize::try_from(group.metadata().num_rows())?;
        ensure!(rows <= expected - seen, "extra taxi rows");
        for offset in (0..rows).step_by(BATCH_ROWS) {
            let n = BATCH_ROWS.min(rows - offset);
            let starts = batch(&mut start, n)?;
            let ends = batch(&mut end, n)?;
            let zones = batch(&mut origin, n)?;
            for ((start, end), zone) in starts.into_iter().zip(ends).zip(zones) {
                if let (Some(a), Some(b), Some(z)) = (start, end, zone)
                    && let Some((x, y)) = trip(month, a, b, z)
                {
                    emit(x, y)?;
                }
            }
        }
        seen += rows;
    }
    ensure!(seen == expected, "incomplete taxi month");
    Ok(())
}

pub(super) fn prepare(job: &mut Job) -> Result<Prepared> {
    let dir = tempfile::tempdir_in("target")?;
    let mut train = BufWriter::new(File::create(dir.path().join("train"))?);
    let mut test = BufWriter::new(File::create(dir.path().join("test"))?);
    let mut labels = Vec::with_capacity(job.train);
    let mut truth = Vec::with_capacity(job.test);
    let first = usize::from(job.case == Case::TaxiFeb);
    for (month, &rows) in ROWS.iter().enumerate().skip(first) {
        let reader = SerializedFileReader::new(TAXI.open(month)?)?;
        scan(&reader, month, rows, |x, y| {
            if month < 2 {
                train.write_all(bytemuck::cast_slice(&x))?;
                labels.push(y);
            } else {
                test.write_all(bytemuck::cast_slice(&x))?;
                truth.push(y);
            }
            Ok(())
        })?;
    }
    ensure!(!labels.is_empty() && !truth.is_empty(), "empty taxi split");
    train.write_all(bytemuck::cast_slice(&labels))?;
    train.flush()?;
    test.flush()?;
    job.train = labels.len();
    job.test = truth.len();
    let mean = labels.iter().sum::<f64>() / job.train as f64;
    Ok(Prepared {
        dir,
        targets: Targets::Dense {
            truth: Vector::from_vec(truth),
            dummy: vec![mean; job.test],
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::{
        data_type::{Int32Type, Int64Type},
        file::writer::SerializedFileWriter,
        schema::parser::parse_message_type,
    };

    #[test]
    fn durations_never_enter_predictors_and_late_labels_cannot_train() {
        let a = trip(0, JAN, JAN + MINUTE, 132).unwrap();
        let b = trip(0, JAN, JAN + 2 * HOUR, 132).unwrap();
        assert_eq!(a.0, b.0);
        assert_eq!((a.1, b.1), (1., 120.));
        assert_eq!(&a.0[10..], &[0., 1., 0.]);
        assert!(trip(1, MAR - MINUTE, MAR, 132).is_none());
        assert!(trip(1, MAR, MAR + MINUTE, 132).is_none());
        assert!(trip(2, MAR, MAR + MINUTE, 264).is_none());
        assert!(trip(2, MAR, i64::MIN, 1).is_none());
        assert!(trip(2, SPRING_FORWARD - MINUTE, SPRING_FORWARD + HOUR, 1).is_none());
    }

    #[test]
    fn parquet_projection_aligns_independent_nulls_and_checks_time_units() -> Result<()> {
        let schema = "message trips {
            OPTIONAL INT64 tpep_pickup_datetime (TIMESTAMP(MICROS,false));
            OPTIONAL INT32 PULocationID;
            OPTIONAL INT64 tpep_dropoff_datetime (TIMESTAMP(MICROS,false));
        }";
        for unit in ["MICROS", "MILLIS"] {
            let file = tempfile::tempfile()?;
            let fields = parse_message_type(&schema.replace("MICROS", unit))?;
            let mut writer =
                SerializedFileWriter::new(file.try_clone()?, fields.into(), Default::default())?;
            let mut group = writer.next_row_group()?;
            let mut start = group.next_column()?.unwrap();
            start.typed::<Int64Type>().write_batch(
                &[JAN, JAN + HOUR, JAN + DAY],
                Some(&[0, 1, 1, 1]),
                None,
            )?;
            start.close()?;
            let mut zone = group.next_column()?.unwrap();
            zone.typed::<Int32Type>()
                .write_batch(&[1, 132, 138], Some(&[1, 0, 1, 1]), None)?;
            zone.close()?;
            let mut end = group.next_column()?.unwrap();
            end.typed::<Int64Type>().write_batch(
                &[JAN + MINUTE, JAN + MINUTE, JAN + DAY + 3 * MINUTE],
                Some(&[1, 1, 0, 1]),
                None,
            )?;
            end.close()?;
            group.close()?;
            writer.close()?;
            let reader = SerializedFileReader::new(file)?;
            let mut kept = Vec::new();
            let result = scan(&reader, 0, 4, |x, y| {
                kept.push((x, y));
                Ok(())
            });
            if unit == "MICROS" {
                result?;
                assert_eq!(kept, [(features(JAN + DAY, 138), 3.)]);
            } else {
                assert!(result.is_err());
            }
        }
        Ok(())
    }
}
