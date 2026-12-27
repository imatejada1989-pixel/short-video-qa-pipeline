#!/usr/bin/env python3
"""Generate deterministic 33x33x33 .cube 3D LUTs for the Miami Vice / Vice City grade.

Creates a base 100% Miami Vice LUT (cyan-teal shadows, subtle magenta midtone lift,
warm sunset-coral highlights) and blended strength variants (0.0 .. 1.0) so ffmpeg
can apply exact per-account grade strength in a single lut3d pass.
"""
from __future__ import annotations

from pathlib import Path


def _clamp(v: float) -> float:
    return max(0.0, min(1.0, v))


def _miami_vice_transform(r: float, g: float, b: float) -> tuple[float, float, float]:
    # Luma (Rec.709)
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    # Smooth weights for shadows, midtones, highlights
    shadow_w = (1.0 - luma) ** 2
    high_w = luma ** 2
    mid_w = max(0.0, 1.0 - shadow_w - high_w)

    # Mild S-curve contrast without crushing HUD readability
    def scurve(x: float) -> float:
        return x + 0.08 * (x - 0.5) * (1.0 - abs(2.0 * x - 1.0))

    r1, g1, b1 = scurve(r), scurve(g), scurve(b)

    # Shadows -> Vice teal/cyan; Mids -> subtle neon magenta; Highs -> warm sunset coral
    r_out = r1 - 0.075 * shadow_w + 0.065 * mid_w + 0.090 * high_w
    g_out = g1 + 0.045 * shadow_w - 0.035 * mid_w + 0.015 * high_w
    b_out = b1 + 0.110 * shadow_w + 0.055 * mid_w - 0.055 * high_w
    return (_clamp(r_out), _clamp(g_out), _clamp(b_out))


def write_cube_lut(out_path: Path, strength: float = 1.0, size: int = 33) -> Path:
    if not (0.0 <= strength <= 1.0):
        raise ValueError(f"LUT strength must be in [0.0, 1.0], got {strength}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f'TITLE "Miami Vice Grade (strength={strength:.2f})"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    denom = float(size - 1)
    # .cube order: B outer, G middle, R inner (red varies fastest)
    for bi in range(size):
        b = bi / denom
        for gi in range(size):
            g = gi / denom
            for ri in range(size):
                r = ri / denom
                tr, tg, tb = _miami_vice_transform(r, g, b)
                rr = _clamp(r + strength * (tr - r))
                gg = _clamp(g + strength * (tg - g))
                bb = _clamp(b + strength * (tb - b))
                lines.append(f"{rr:.6f} {gg:.6f} {bb:.6f}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    here = Path(__file__).resolve().parent
    write_cube_lut(here / "miami_vice_33.cube", strength=1.0, size=33)
    for pct in (20, 25, 35, 40, 45, 55):
        write_cube_lut(here / f"miami_vice_s{pct}.cube", strength=pct / 100.0, size=33)
    print("Generated Miami Vice 33x33x33 .cube LUTs in", here)


if __name__ == "__main__":
    main()
