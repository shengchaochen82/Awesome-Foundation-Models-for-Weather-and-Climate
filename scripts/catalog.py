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
HEADERS = (
    ["Paper", "Venue", "Year", "Resources"],
    ["Model", "Paper", "Venue", "Year", "Resources"],
    ["Dataset", "Paper or documentation", "Venue", "Year", "Resources"],
)
ARXIV = re.compile(
    r"https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})"
    r"(?:v\d+)?(?:\.pdf)?/?(?:[?#].*)?",
    re.IGNORECASE,
)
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


def reference_keys(row):
    """Match a published paper with its preprint, including versioned links."""
    yield "title", " ".join(row[3].casefold().split())
    for url in (row[6], *row[COLUMNS.index("arXiv")].split(" | ")):
        if not url:
            continue
        preprint = ARXIV.fullmatch(url)
        if preprint:
            yield "arXiv", preprint[1]
        else:
            yield "reference", url.rstrip("/")


def entries(page):
    topic = None
    width = None
    lines = enumerate(page.read_text(encoding="utf-8").splitlines(), 1)
    for number, line in lines:
        if line.startswith("## "):
            topic = line[3:].strip()
            width = None
            previous_year = 9999
        line = line.strip()
        if not line.startswith("|") and not line.endswith("|"):
            continue
        location = f"docs/{page.name}:{number}"
        if not line.startswith("|") or not line.endswith("|"):
            raise ValueError(f"Expected a pipe at each end of the row at {location}")
        cells = [cell.strip() for cell in line[1:-1].split("|")]
        if cells in HEADERS:
            if not topic or width is not None:
                raise ValueError(f"Expected one table per topic at {location}")
            width = len(cells)
            _, separator = next(lines, (None, ""))
            parts = separator.strip().split("|")
            if (
                len(parts) != width + 2
                or parts[0]
                or parts[-1]
                or not all(
                    re.fullmatch(r":?-+:?", part.strip()) for part in parts[1:-1]
                )
            ):
                raise ValueError(
                    f"Expected a {width}-column separator after {location}"
                )
            continue
        if not width or len(cells) != width or not cells[0]:
            raise ValueError(f"Unexpected table format at {location}")
        paper, venue, year, resources = cells[-4:]
        ref = LINK.fullmatch(paper)
        if not ref or not venue or not re.fullmatch(r"(?:19|20)\d\d", year):
            raise ValueError(f"Check title, venue and year at {location}")
        if int(year) > previous_year:
            raise ValueError(f"Expected descending years at {location}")
        previous_year = int(year)
        name = cells[0] if width == 5 else ""
        title = LINK.sub(r"\1", paper)
        if not name and " · " in title and not title.startswith("Retracted"):
            name, title = title.split(" · ", 1)
        if venue == "arXiv" and not ARXIV.fullmatch(ref[2]):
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
    seen = {}
    for page in sorted(DOCS.glob("*.md")):
        for row in entries(page):
            for key in dict.fromkeys(reference_keys(row)):
                if key in seen:
                    kind, value = key
                    raise ValueError(
                        f"Duplicate {kind} in {seen[key]} and {page.name}: {value}"
                    )
                seen[key] = page.name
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
