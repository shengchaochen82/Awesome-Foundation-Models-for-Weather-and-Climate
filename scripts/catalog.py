"""Build the searchable CSV and refresh README counts from the Markdown tables."""

import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
COLUMNS = (
    "Year",
    "Topic",
    "Name",
    "Title",
    "Venue",
    "Paper or documentation",
    "Code",
    "Data",
    "Weights",
    "Other resources",
)


def entries(page):
    topic = None
    for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("## "):
            topic = line[3:]
        if not line.startswith("|") or "](" not in line:
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if not topic or len(cells) not in (3, 4):
            raise ValueError(f"Unexpected table format at {page.name}:{number}")
        paper, source, resources = cells[-3:]
        ref = LINK.search(paper)
        venue, _, year = LINK.sub(r"\1", source).rpartition(" ")
        if not ref or not venue or not re.fullmatch(r"\d{4}", year):
            raise ValueError(f"Check title, venue and year at {page.name}:{number}")
        name = cells[0] if len(cells) == 4 else ""
        title = LINK.sub(r"\1", paper)
        if not name and " · " in title and not title.startswith("Retracted"):
            name, title = title.split(" · ", 1)
        links = {"Code": [], "Data": [], "Weights": [], "Other resources": []}
        for label, url in LINK.findall(source + " " + resources):
            if label in links:
                links[label].append(url)
            elif label == "Code and data":
                links["Code"].append(url)
                links["Data"].append(url)
            else:
                links["Other resources"].append(f"{label} {url}")
        yield (
            year,
            topic,
            name,
            title,
            venue,
            ref[2],
            *(" | ".join(values) for values in links.values()),
        )


def main():
    counts = Counter()
    rows = []
    seen = set()
    for page in sorted(DOCS.glob("*.md")):
        for row in entries(page):
            if row[5] in seen:
                raise ValueError(f"Duplicate reference in {page.name}: {row[5]}")
            seen.add(row[5])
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

    with (DOCS / "catalog.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(sorted(rows, key=lambda r: (-int(r[0]), r[1], r[3].lower())))
    readme.write_text(text, encoding="utf-8")
    print(f"{len(rows)} entries in {len(counts)} catalogs")


if __name__ == "__main__":
    main()
