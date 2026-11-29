"""Generate examples/sample.pdf using only the standard library.

The content is self-written and public domain. No external PDF library is needed.
"""

from __future__ import annotations

from pathlib import Path


PAGES = [
    [
        "Aurora Field Notes - Volume 1",
        "",
        "Page 1. Purpose of this document",
        "",
        "This sample document was written for the LangChain RAG internship task.",
        "It is public domain and may be copied freely. It contains three pages.",
        "The Aurora project studies coastal weather and the migration of shorebirds.",
        "Field stations record temperature, wind speed, and bird counts every morning.",
        "All observations are stored in plain text notes before being archived.",
    ],
    [
        "Page 2. Methods and equipment",
        "",
        "Each field station uses a calibrated anemometer and a mercury thermometer.",
        "Observers visit the transect at sunrise and record a ten-minute count.",
        "The lead researcher reviews the logs every Friday before publication.",
        "Data is checked for duplicates, then merged into the central register.",
        "The central register is named AuroraRegister and is updated weekly.",
        "Errors are flagged with the station code and the date of observation.",
    ],
    [
        "Page 3. Key findings and contact",
        "",
        "The spring migration peaked in the third week of April.",
        "Wind direction was the strongest predictor of shorebird counts.",
        "The highest single-day count was one thousand four hundred birds.",
        "The project lead is Dr. Lena Aurora, contactable via the field station.",
        "Future work will add rainfall measurements and evening counts.",
        "This is the final page of the sample document.",
    ],
]


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _validate_startxref(data: bytes) -> None:
    marker = data.rfind(b"startxref")
    if marker < 0:
        raise ValueError("Generated PDF is missing startxref")
    pointer_text = data[marker + len(b"startxref") :].lstrip().splitlines()[0].strip()
    pointer = int(pointer_text)
    if (
        pointer <= 0
        or pointer >= len(data)
        or data[pointer : pointer + len(b"xref")] != b"xref"
        or data[pointer - 1 : pointer] not in {b"\n", b"\r", b" ", b"\t"}
    ):
        raise ValueError(f"Generated PDF has an incorrect startxref pointer: {pointer}")


def build_pdf() -> bytes:
    objects: list[bytes] = []

    def add(content: str) -> int:
        objects.append(content.encode("latin-1"))
        return len(objects)

    font_id = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    pages_id = len(objects) + 1
    objects.append(b"")

    page_ids: list[int] = []
    content_ids: list[int] = []
    for lines in PAGES:
        stream = "BT\n/F1 14 Tf\n50 760 Td\n16 TL\n"
        for line in lines:
            stream += f"({_escape(line)}) Tj\nT*\n"
        stream += "ET"
        content_ids.append(add(f"<< /Length {len(stream.encode('latin-1'))} >>\nstream\n{stream}\nendstream"))

    for content_id in content_ids:
        page_ids.append(
            add(
                f"<< /Type /Page /Parent {pages_id} 0 R "
                f"/MediaBox [0 0 612 792] /Resources << /Font << /F1 {font_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            )
        )

    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("latin-1")
    catalog_id = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>")

    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, content in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode("ascii"))
        output.extend(content)
        output.extend(b"\nendobj\n")

    xref_offset = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    result = bytes(output)
    _validate_startxref(result)
    return result


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "examples" / "sample.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(build_pdf())
    print(f"Wrote {target} ({target.stat().st_size} bytes)")
