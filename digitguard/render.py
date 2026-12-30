"""Dependency-free rendering: PNG encoding and a standalone HTML report."""

from __future__ import annotations

import base64
import html
import struct
import zlib
from pathlib import Path

import numpy as np

from .audit import AuditReport
from .data import DigitDataset

STYLE = """
body{font:15px/1.5 system-ui,sans-serif;margin:2rem auto;max-width:960px;
padding:0 1rem;color:#1f2937}h1{margin-bottom:0}
table{border-collapse:collapse}td,th{border:1px solid #d1d5db;padding:.3rem .7rem}
.grid{display:flex;flex-wrap:wrap;gap:.7rem}.card{border:1px solid #d1d5db;
border-radius:6px;padding:.5rem;width:112px;font-size:12px;text-align:center}
.card img{width:84px;height:84px;image-rendering:pixelated}
.relabel{border-color:#0f766e}.drop{border-color:#b91c1c}
"""


def encode_png(image: np.ndarray) -> bytes:
    """Encode a 2-D array with values in [0, 1] as an 8-bit greyscale PNG."""
    if image.ndim != 2:
        raise ValueError("expected a 2-D image")
    pixels = np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    height, width = pixels.shape

    def chunk(kind: bytes, body: bytes) -> bytes:
        checksum = zlib.crc32(kind + body)
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", checksum)

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    lines = b"".join(b"\x00" + row.tobytes() for row in pixels)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(lines))
        + chunk(b"IEND", b"")
    )


def data_uri(image: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(encode_png(image)).decode()


def sample_record(dataset: DigitDataset, report: AuditReport, index: int) -> dict:
    """JSON-ready description of one sample."""
    return {
        "index": int(index),
        "given": int(report.given[index]),
        "suggested": int(report.suggested[index]),
        "score": round(float(report.score[index]), 4),
        "action": str(report.action[index]),
        "image": data_uri(dataset.images[index]),
    }


def _card(record: dict) -> str:
    return (
        f'<div class="card {html.escape(record["action"])}">'
        f'<img alt="sample {record["index"]}" src="{record["image"]}">'
        f"<div>#{record['index']}</div>"
        f"<div>label {record['given']} → {record['suggested']}</div>"
        f"<div>{html.escape(record['action'])} · {record['score']:.2f}</div></div>"
    )


def write_html_report(
    dataset: DigitDataset,
    report: AuditReport,
    path: str | Path,
    title: str = "DigitGuard audit",
    limit: int = 120,
) -> Path:
    """Write a single self-contained HTML file showing the top suspects."""
    summary = report.summary()
    rows = "".join(
        f"<tr><td>{html.escape(key)}</td><td>{html.escape(str(value))}</td></tr>"
        for key, value in summary.items()
        if key != "top_label_flows"
    )
    flows = "".join(
        f"<tr><td>{f['given']} → {f['suggested']}</td><td>{f['count']}</td></tr>"
        for f in summary["top_label_flows"]
    )
    cards = "".join(
        _card(sample_record(dataset, report, i)) for i in report.ranking()[:limit]
    )
    document = (
        f'<!DOCTYPE html><html lang="en"><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title><style>{STYLE}</style>"
        f"<h1>{html.escape(title)}</h1><h2>Summary</h2><table>{rows}</table>"
        f"<h2>Most frequent label changes</h2>"
        f"<table><tr><th>given → suggested</th><th>samples</th></tr>{flows}</table>"
        f'<h2>Most suspicious samples</h2><div class="grid">{cards}</div></html>'
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
    return path
