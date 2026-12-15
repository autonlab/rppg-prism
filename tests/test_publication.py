"""Check the project page, evaluation settings and citation metadata."""

from importlib.metadata import metadata
from pathlib import Path
import re
from xml.etree import ElementTree

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def test_paper_search_parameters():
    config = yaml.safe_load((ROOT / "config/paper-grid.yaml").read_text())
    paper = config["prism"]
    np.testing.assert_allclose(paper["alphas"], np.linspace(0.5, 1, 10))
    np.testing.assert_allclose(paper["lams"], np.logspace(-2, 0, 10))
    assert paper["k"] == 1 / 3


def test_readme_and_site_report_same_error():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    page = (DOCS / "index.html").read_text(encoding="utf-8")
    pattern = r"mean absolute error was (?:\*\*|<strong>)(\d+\.\d+) bpm"
    assert re.findall(pattern, readme) == re.findall(pattern, page) == ["3.99"]


def test_recording_conditions_and_citation():
    page = (DOCS / "index.html").read_text(encoding="utf-8")
    ids = re.findall(r'data-condition="([^"]+)"', page)
    assert len(ids) == 11
    assert set(ids) == {"B", "SY", "MY", "FY", "S", "PS", "W", "G", "FM", "2M", "3M"}
    assert 'href="paper.bib" download=' in page
    assert (DOCS / "paper.bib").is_file()
    assert 'id="above"' in page and 'id="normal"' in page
    assert 'id="guide"' in page and 'id="notices"' in page
    assert "autonlab/rppg-prism/blob/main/" not in page
    assert "git clone" not in page
    assert "Illustration only" in page


def test_diagram_and_brand_assets():
    page = (DOCS / "index.html").read_text(encoding="utf-8")
    diagram = DOCS / "illustrations/setup.svg"
    ElementTree.parse(diagram)
    assert diagram.read_text().split("<defs>")[1].split("</defs>")[0].strip() in page
    for name in ("auton_logo", "cmu-wordmark-horizontal-r"):
        path = f"brand/{name}.png"
        assert f'src="{path}"' in page
        assert (DOCS / path).read_bytes().startswith(b"\x89PNG")


def test_readme_links():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", readme)
    assert links
    for link in links:
        if link.startswith(("https://", "http://")):
            continue
        path, _, anchor = link.partition("#")
        target = ROOT / (path or "README.md")
        assert target.is_file(), link
        if anchor:
            headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)
            assert anchor in {h.lower().replace(" ", "-") for h in headings}, link


def test_readme_animation():
    path = "docs/illustrations/protocol.gif"
    assert f'src="{path}"' in (ROOT / "README.md").read_text(encoding="utf-8")
    data = (ROOT / path).read_bytes()
    assert data.startswith(b"GIF89a")
    width = int.from_bytes(data[6:8], "little")
    height = int.from_bytes(data[8:10], "little")
    assert (width, height) == (1080, 702)
    assert b"NETSCAPE2.0\x03\x01\0\0\0" in data


def test_citation_matches_sources():
    page = (DOCS / "index.html").read_text(encoding="utf-8")
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    paper = citation["preferred-citation"]
    bib = (DOCS / "paper.bib").read_text(encoding="utf-8").strip()
    assert bib in page and paper["title"] in bib
    assert paper["authors"] == citation["authors"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert paper["title"] in readme and paper["collection-title"] in readme
    names = [f"{a['given-names']} {a['family-names']}" for a in paper["authors"]]
    byline = ", ".join(names[:-1]) + ", and " + names[-1]
    assert byline in page and byline in readme
    for author in paper["authors"]:
        assert f"{author['family-names']}, {author['given-names']}" in bib


def test_distribution_includes_license_terms():
    required = {"LICENSE.md", "THIRD_PARTY_NOTICES.md", "licenses/rPPG-Toolbox.txt", "licenses/SciPy-1.15.2.txt"}
    assert required <= set(metadata("prism").get_all("License-File", []))
    notice = (ROOT / "LICENSE.md").read_text(encoding="utf-8")
    assert all(name in notice for name in required - {"LICENSE.md"})
    terms = (ROOT / "licenses/rPPG-Toolbox.txt").read_text(encoding="utf-8")
    assert terms.startswith("Version 1.1, Nov 20, 2022")
    assert terms.rstrip().endswith("END OF TERMS AND CONDITIONS")
