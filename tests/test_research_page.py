"""The research page's builder must refuse a broken page instead of calling it a success."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

RESEARCH = Path(__file__).parent.parent / "research"


@pytest.fixture
def report(tmp_path):
    return Path(shutil.copytree(RESEARCH / "report", tmp_path / "report"))


def build(report):
    result = subprocess.run([sys.executable, "assemble.py"], cwd=report, capture_output=True, text=True)
    return result.returncode, result.stdout


def test_the_published_page_is_exactly_what_the_sources_build(report):
    code, _ = build(report)
    assert code == 0
    assert (report.parent / "fighters-that-talk.html").read_bytes() == (RESEARCH / "fighters-that-talk.html").read_bytes()


def test_a_citation_of_an_unknown_source_fails_the_build(report):
    section = report / "sections_out" / "s4.html"
    section.write_text(section.read_text().replace('data-src="physical-competition-8"', 'data-src="made-up"', 1))
    code, output = build(report)
    assert code == 1 and "made-up" in output


def test_a_link_to_a_section_that_does_not_exist_fails_the_build(report):
    section = report / "sections_out" / "s4.html"
    section.write_text(section.read_text().replace('href="#s7"', 'href="#s77"', 1))
    code, output = build(report)
    assert code == 1 and "#s77" in output


@pytest.mark.parametrize("missing", ["editor/s8.html", "sections_out/s4.html"])
def test_a_missing_section_fails_the_build(report, missing):
    (report / missing).unlink()
    code, output = build(report)
    assert code == 1 and missing in output
