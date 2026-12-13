//! Back-to-front quad strips for the initial, script-free density plot.
use anyhow::{Result, ensure};
use std::{fmt::Write, fs};

const N: usize = 46;

fn point(i: usize, j: usize) -> String {
    let (u, v) = (i as f64 / N as f64, j as f64 / N as f64);
    let mode = |a: f64, b: f64, s: f64| (-((u - a).powi(2) + (v - b).powi(2)) / (2. * s * s)).exp();
    let z = 202. * mode(0.28, 0.59, 0.133) + 118. * mode(0.71, 0.34, 0.123);
    format!(
        "{:.1},{:.1}",
        354. + 339. * (v - u),
        186. + 129. * (u + v) - z
    )
}

pub fn render(write: bool) -> Result<()> {
    let mut svg = String::from(
        r##"<svg viewBox="0 0 720 488" xmlns="http://www.w3.org/2000/svg">
<title>Two peaks in a kernel density estimate</title>
<defs>
<linearGradient id="grid" x2="0" y2="1">
 <stop stop-color="#ffe4bc"/><stop offset=".42" stop-color="#ff8559"/>
 <stop offset="1" stop-color="#ef592f" stop-opacity=".45"/>
</linearGradient>
<linearGradient id="shade" x2="0" y2="1">
 <stop stop-color="#9f4327"/><stop offset=".6" stop-color="#411e19"/>
 <stop offset="1" stop-color="#171c22"/>
</linearGradient>
<pattern id="dots" width="22" height="22" patternUnits="userSpaceOnUse">
 <circle cx="1" cy="1" r=".95" fill="#62727a" opacity=".42"/>
</pattern>
<radialGradient id="mask"><stop offset=".6" stop-color="white"/><stop offset="1"/></radialGradient>
<mask id="fade"><ellipse cx="367" cy="237" rx="372" ry="255" fill="url(#mask)"/></mask>
</defs>
<rect width="720" height="488" mask="url(#fade)" fill="url(#dots)"/>
<g fill="none" stroke="#6a9299" stroke-width="1">
<path d="M15 335 354 464 693 335M15 315v20M693 315v20M354 444v20" opacity=".55"/>
<path d="M15 315 354 186 693 315M354 186V56" stroke-dasharray="3 6"/>
</g>
"##,
    );
    let row = |i| (0..=N).map(|j| point(i, j)).collect::<Vec<_>>();
    let mut prev = row(0);
    for i in 1..=N {
        let next = row(i);
        let strip = prev
            .iter()
            .chain(next.iter().rev())
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(" ");
        let cross: String = prev
            .iter()
            .zip(&next)
            .map(|(a, b)| format!("M{a} {b}"))
            .collect();
        writeln!(
            svg,
            r#"<path d="M{strip}Z" fill="url(#shade)" stroke="url(#grid)" stroke-width="1.18"/>"#
        )?;
        writeln!(
            svg,
            r#"<path d="{cross}" fill="none" stroke="url(#grid)" stroke-opacity=".76" stroke-width="1.02"/>"#
        )?;
        prev = next;
    }
    svg.push_str(
        r##"<g stroke="#91e8d0" stroke-width="1.15" fill="none">
 <path d="M221 203 165 147H68M459 98 531 26H630"/>
 <circle cx="221" cy="203" r="4" fill="#91e8d0"/><circle cx="459" cy="98" r="4" fill="#91e8d0"/>
 <circle cx="221" cy="203" r="10" opacity=".65"/><circle cx="459" cy="98" r="10" opacity=".65"/>
 <path d="M64 147h8m-4-4v8M626 26h8m-4-4v8M64 72h12m-6-6v12M640 374h12m-6-6v12"/>
</g>
<g font-family="monospace" font-size="12" letter-spacing="1.6" fill="#91e8d0">
 <text x="68" y="135">MODE 02</text><text x="536" y="16">MODE 01</text>
</g></svg>
"##,
    );
    let path = "docs/terrain.svg";
    if write {
        fs::write(path, &svg)?;
    }
    ensure!(
        fs::read_to_string(path)? == svg,
        "stale initial figure: run cargo xtask terrain --write"
    );
    println!("Verified {path}");
    Ok(())
}
