"""Render a deterministic isometric density field, back to front, as an SVG."""
from math import exp
from pathlib import Path


def density(u, v):
    def mode(a, b, sigma):
        return exp(-((u - a) ** 2 + (v - b) ** 2) / (2 * sigma**2))
    return 202 * mode(0.28, 0.59, 0.133) + 118 * mode(0.71, 0.34, 0.123)


def point(u, v, z=0):
    return 354 + 339 * (v-u), 186 + 129 * (u+v) - z


def path(points):
    return "M" + " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def render():
    yield '''<svg viewBox="0 0 720 488" xmlns="http://www.w3.org/2000/svg">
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
</g>'''
    n = 46
    rows = []
    for i in range(n+1):
        u = i/n
        rows.append([point(u, j/n, density(u, j/n)) for j in range(n+1)])
    for i in range(n):
        a, b = rows[i:i+2]
        # Quad strips occlude previous rows. Add a second, orthogonal family of lines.
        strip = path(a + b[::-1]) + "Z"
        cross = "".join(path(pair) for pair in zip(a, b))
        yield f'<path d="{strip}" fill="url(#shade)" stroke="url(#grid)" stroke-width="1.18"/>'
        yield f'<path d="{cross}" fill="none" stroke="url(#grid)" stroke-opacity=".76" stroke-width="1.02"/>'
    yield '''<g stroke="#91e8d0" stroke-width="1.15" fill="none">
 <path d="M221 203 165 147H68M459 98 531 26H630"/>
 <circle cx="221" cy="203" r="4" fill="#91e8d0"/><circle cx="459" cy="98" r="4" fill="#91e8d0"/>
 <circle cx="221" cy="203" r="10" opacity=".65"/><circle cx="459" cy="98" r="10" opacity=".65"/>
 <path d="M64 147h8m-4-4v8M626 26h8m-4-4v8M64 72h12m-6-6v12M640 374h12m-6-6v12"/>
</g>
<g font-family="monospace" font-size="12" letter-spacing="1.6" fill="#91e8d0">
 <text x="68" y="135">MODE 02</text><text x="536" y="16">MODE 01</text>
</g></svg>'''


if __name__ == "__main__":
    (Path(__file__).resolve().parents[1] / "docs" / "terrain.svg").write_text("\n".join(render()) + "\n")
