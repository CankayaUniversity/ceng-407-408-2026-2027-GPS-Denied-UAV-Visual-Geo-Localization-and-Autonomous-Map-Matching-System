"""Save the synthetic map as a PNG and open it.

With --frames, outline where run_synthetic.py takes its camera frames
(same --seed, --map-size and --frames give the same places).
"""

import argparse
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_synthetic import ALTITUDE, FOV, RESOLUTION

from uav_geoloc.synthetic import make_world
from uav_geoloc.tiling import ground_footprint_m


def save_png(path: Path, image: np.ndarray) -> None:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    height, width = image.shape[:2]
    rows = b"".join(b"\x00" + row.tobytes() for row in image)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def draw_frame(image: np.ndarray, col: float, row: float, heading_deg: float, side: float) -> None:
    """Red outline of a frame; the yellow line points in the flight direction."""
    h = np.radians(heading_deg)
    right = np.array([np.cos(h), np.sin(h)])  # (col, row) directions
    up = np.array([np.sin(h), -np.cos(h)])
    centre, half = np.array([col, row]), side / 2
    corners = [
        centre + half * (x * right + y * up) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    lines = [(corners[i], corners[(i + 1) % 4], (255, 30, 30)) for i in range(4)]
    lines.append((centre, centre + half * up, (255, 230, 0)))
    for start, end, colour in lines:
        for t in np.linspace(0, 1, int(side) * 2):
            c, r = (start + t * (end - start)).astype(int)
            image[max(r - 1, 0) : r + 2, max(c - 1, 0) : c + 2] = colour


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map-size", type=int, default=2000, help="pixels")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frames", type=int, default=0, help="number of frames to outline")
    p.add_argument("--output", type=Path, default=Path("data/sentetik_harita.png"))
    p.add_argument("--no-open", action="store_true")
    args = p.parse_args()

    image = make_world(args.map_size, args.seed)
    if args.frames:
        rng = np.random.default_rng(args.seed)
        footprint = ground_footprint_m(ALTITUDE, FOV)
        extent = args.map_size * RESOLUTION
        # Must draw in the same order as run_synthetic.py.
        truth = rng.uniform(footprint, extent - footprint, (args.frames, 2))
        headings = rng.uniform(0, 360, args.frames)
        for (east, south), heading in zip(truth, headings, strict=True):
            draw_frame(
                image, east / RESOLUTION, south / RESOLUTION, heading, footprint / RESOLUTION
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_png(args.output, image)
    print(f"saved {args.output}")
    if not args.no_open and sys.platform == "darwin":
        subprocess.run(["open", str(args.output)], check=False)


if __name__ == "__main__":
    main()
