"""Build the CSV and README counts from the topic pages. Run with --check in CI."""

import argparse
import csv
import io
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
COLUMNS = (
    "Year",
    "Topic",
    "Name",
    "Title",
    "Venue",
    "Status",
    "Paper or documentation",
    "Code",
    "Data",
    "Weights",
    "Inference",
    "Sample data",
    "Data subset",
    "Third-party code",
    "Project",
    "arXiv",
    "Full text",
    "Other resources",
)
RESOURCE_COLUMNS = {key.lower(): key for key in COLUMNS[7:-1]}
RESOURCE_COLUMNS.update({"pdf": "Full text", "code (third-party)": "Third-party code"})
# Some datasets link each field, scenario or resolution separately.
for label in (
    "single levels",
    "pressure levels",
    "precipitation",
    "temperature",
    "isimip3a",
    "isimip3b",
    "high-res",
    "low-res",
    "qa data",
    "series",
    "images",
):
    RESOURCE_COLUMNS[label] = "Data"


def resource_columns(cell):
    """Keep shared archives in each applicable column and preserve qualified labels."""
    buckets = {name: [] for name in COLUMNS[7:]}
    if not cell or (cell != "—" and LINK.sub("", cell).replace("·", "").strip()):
        raise ValueError(f"Unrecognized resource markup {cell!r}")
    for label, url in LINK.findall(cell):
        kinds = re.split(r" (?:and|\+) ", label.lower())
        for kind in kinds:
            if kind in RESOURCE_COLUMNS:
                buckets[RESOURCE_COLUMNS[kind]].append(url)
        if any(kind not in RESOURCE_COLUMNS for kind in kinds):
            buckets["Other resources"].append(f"{label} {url}")
    return [" | ".join(dict.fromkeys(values)) for values in buckets.values()]


def publication_status(title, venue):
    if title.startswith("Retracted"):
        return "Retracted"
    if venue == "arXiv":
        return "Preprint"
    if "accepted" in venue.lower():
        return "Accepted"
    if venue == "Software release":
        return "Software"
    if "thesis" in venue.lower():
        return "Thesis"
    return "Published"


def entries(page):
    topic = None
    width = None
    for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("## "):
            topic = line[3:]
            width = None
            previous_year = 9999
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[-3:] == ["Venue", "Year", "Resources"]:
            width = len(cells)
            continue
        if all(re.fullmatch(r":?-+:?", cell) for cell in cells):
            continue
        location = f"{page.name}:{number}"
        if not topic or width not in (4, 5) or len(cells) != width:
            raise ValueError(f"Unexpected table format at {location}")
        paper, venue, year, resources = cells[-4:]
        ref = LINK.search(paper)
        if not ref or not venue or not re.fullmatch(r"(?:19|20)\d\d", year):
            raise ValueError(f"Check title, venue and year at {location}")
        if int(year) > previous_year:
            raise ValueError(f"Expected descending years at {location}")
        previous_year = int(year)
        name = cells[0] if width == 5 else ""
        title = LINK.sub(r"\1", paper)
        if not name and " · " in title and not title.startswith("Retracted"):
            name, title = title.split(" · ", 1)
        if venue == "arXiv" and "arxiv.org/abs/" not in ref[2]:
            raise ValueError(f"Check preprint link at {location}")
        if ref[2] in {url for _, url in LINK.findall(resources)}:
            raise ValueError(f"Repeated paper link at {location}")
        yield (
            year,
            topic,
            name,
            title,
            venue,
            publication_status(title, venue),
            ref[2],
            *resource_columns(resources),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Fail on stale files without writing"
    )
    args = parser.parse_args()
    counts = Counter()
    rows = []
    seen = set()
    for page in sorted(DOCS.glob("*.md")):
        for row in entries(page):
            key = row[6].rstrip("/")
            if key in seen:
                raise ValueError(f"Duplicate reference in {page.name}: {key}")
            seen.add(key)
            counts[page.name] += 1
            rows.append(row)

    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    for page, count in counts.items():
        pattern = rf"(\(docs/{re.escape(page)}\)\*\*<br>)\d+"
        text, matches = re.subn(pattern, rf"\g<1>{count}", text)
        if matches != 1:
            raise ValueError(f"Expected one collection row for {page}")
    data = counts["datasets.md"]
    text, matches = re.subn(
        r"Explore \*\*\d+ papers\*\* and \*\*\d+ datasets and benchmarks\*\*",
        f"Explore **{len(rows) - data} papers** and **{data} datasets and benchmarks**",
        text,
    )
    if matches != 1:
        raise ValueError("Missing README summary")

    # Count records, not URLs. An archive can provide several resource types.
    labels = {
        "Code": "with code",
        "Data": "with data",
        "Weights": "with weights",
        "Inference": "with inference scripts",
    }
    totals = []
    for column, label in labels.items():
        index = COLUMNS.index(column)
        count = sum(bool(row[index]) for row in rows)
        totals.append(f"<strong>{count}</strong> {label}")
    summary = " &nbsp;·&nbsp; ".join(totals)
    text, matches = re.subn(
        r"<!-- resource-counts -->.*?<!-- /resource-counts -->",
        f'<!-- resource-counts -->\n<p align="center">{summary}</p>\n<!-- /resource-counts -->',
        text,
        flags=re.DOTALL,
    )
    if matches != 1:
        raise ValueError("Expected one resource summary in README")

    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(sorted(rows, key=lambda r: (-int(r[0]), r[1], r[3].lower())))
    for target, content in [(DOCS / "catalog.csv", output.getvalue()), (readme, text)]:
        if args.check:
            if not target.exists() or target.read_text(encoding="utf-8") != content:
                raise SystemExit(
                    f"{target.name} is stale. Run python3 scripts/catalog.py"
                )
        else:
            target.write_text(content, encoding="utf-8")
    print(f"{len(rows)} entries in {len(counts)} catalogs")


if __name__ == "__main__":
    main()
