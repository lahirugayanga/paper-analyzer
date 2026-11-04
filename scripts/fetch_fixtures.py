"""Download the test fixture PDFs listed in tests/fixtures/SOURCES.md."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

FIXTURES = {
    "vector_plots.pdf": "https://arxiv.org/pdf/1412.6980v9",
    "raster_images.pdf": "https://arxiv.org/pdf/1505.04597v1",
    "scanned_report.pdf": "https://ntrs.nasa.gov/api/citations/19660024094/downloads/19660024094.pdf",
    "multi_panel.pdf": "https://arxiv.org/pdf/2312.04888v1",
    "heavy_math.pdf": "https://arxiv.org/pdf/0811.3171v3",
}


def main() -> int:
    target = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
    target.mkdir(parents=True, exist_ok=True)
    for name, url in FIXTURES.items():
        path = target / name
        if path.exists():
            print(f"have {name}")
            continue
        print(f"fetching {name} from {url}")
        request = urllib.request.Request(url, headers={"User-Agent": "paper-analyzer-fixtures/0.1"})
        with urllib.request.urlopen(request, timeout=120) as response:
            path.write_bytes(response.read())
    return 0


if __name__ == "__main__":
    sys.exit(main())
