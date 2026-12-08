"""Contract and documentation-hygiene guards for pyharbinger (Parity Layer 3).

Enforces the automated Layer 3 contract from ``develop/parity.md`` (§4.3):
1. ``__all__`` uniqueness and completeness.
2. Zero occurrences of ``FORBIDDEN_DOCSTRING_PHRASES`` across ``src/pyharbinger`` and ``README.md``.
3. Mandatory ``Parameters``, ``References``, and ``Porting`` sections on public algorithm classes.
4. Rendered 1:1 examples integrity (count, citations, zero tracebacks, zero broken local links/images).
5. Root README dynamic badges and zero hardcoded version strings.
6. Both-sides R ``@references`` check when the sibling ``../harbinger/R`` checkout is readable.
"""
from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

import pyharbinger as ph

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "pyharbinger"
EXAMPLES_ROOT = REPO_ROOT / "examples"
README_PATH = REPO_ROOT / "README.md"
R_REPO_R_DIR = REPO_ROOT.parent / "harbinger" / "R"

FORBIDDEN_DOCSTRING_PHRASES = (
    "native implementation",
    "not a wrapper",
    "no external dependency",
    "zero external dependency",
    "canonical implementation",
    "backport",
)

# Pure infra / plotting / data-loading R files legitimately exempt from @references.
_R_UTILITY_EXEMPT = {
    "har_online_executor.R",
    "har_online_memory.R",
    "har_online_session.R",
    "har_online_sources.R",
    "har_plot_ensemble.R",
    "har_stream_eval.R",
    "har_stream_experiment.R",
    "united_loadfulldata.R",
}


def _has_section(doc: str, name: str) -> bool:
    return bool(re.search(rf"(?m)^{name}(?::|\s*\n-+)", doc))


def _public_algorithm_classes() -> list[type]:
    classes = []
    for name in ph.__all__:
        obj = getattr(ph, name)
        if not inspect.isclass(obj) or obj is ph.Harbinger:
            continue
        if issubclass(obj, ph.Harbinger) or name in (
            "HarEval",
            "HarEvalSoft",
            "TransSax",
            "TransXsax",
        ):
            classes.append(obj)
    return classes


def test_public_exports_complete_and_unique():
    assert len(ph.__all__) == len(set(ph.__all__))
    for name in ph.__all__:
        assert hasattr(ph, name), f"Missing exported symbol: {name}"


def test_docstring_hygiene_no_forbidden_phrases():
    py_files = sorted(SRC_ROOT.rglob("*.py"))
    assert len(py_files) > 0
    for path in [*py_files, README_PATH]:
        text = path.read_text(encoding="utf-8").lower()
        for phrase in FORBIDDEN_DOCSTRING_PHRASES:
            assert phrase not in text, f"Forbidden phrase {phrase!r} found in {path}"


def test_all_algorithm_classes_have_parameters_references_and_porting():
    classes = _public_algorithm_classes()
    assert len(classes) >= 35
    for cls in classes:
        doc = inspect.getdoc(cls) or ""
        assert _has_section(doc, "References"), f"{cls.__name__} missing References section"
        assert _has_section(doc, "Porting"), f"{cls.__name__} missing Porting section"
        sig = inspect.signature(cls.__init__)
        explicit_params = [
            p.name
            for p in sig.parameters.values()
            if p.name != "self"
            and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        ]
        # Also require Parameters if the class explicitly defines *models etc. (excluding DalBase *args/**kwargs)
        has_custom_varargs = cls.__init__ is not ph.Harbinger.__init__ and any(
            p.kind == inspect.Parameter.VAR_POSITIONAL and p.name != "args"
            for p in sig.parameters.values()
        )
        if explicit_params or has_custom_varargs:
            assert _has_section(doc, "Parameters"), f"{cls.__name__} missing Parameters section"


def test_rendered_examples_integrity():
    if not EXAMPLES_ROOT.exists():
        pytest.skip("examples/ directory not present")
    md_files = sorted(
        p for p in EXAMPLES_ROOT.rglob("*.md") if p.name.casefold() != "readme.md"
    )
    assert len(md_files) == 97
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        assert "Traceback (most recent call last)" not in text, f"Traceback in {md}"
        assert "Reference" in text, f"Missing bibliography reference in {md}"
        for match in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", text):
            img = match.group(1)
            if not img.startswith("http"):
                assert (md.parent / img).exists(), f"Broken image {img!r} in {md}"
        for match in re.finditer(r"(?<!!)\[[^\]]+\]\(([^)#]+)", text):
            target = match.group(1)
            if not target.startswith(("http", "mailto:")):
                assert (md.parent / target).exists(), f"Broken link {target!r} in {md}"


def test_readme_dynamic_badges_and_no_hardcoded_versions():
    text = README_PATH.read_text(encoding="utf-8")
    assert "img.shields.io/pypi/v/pyharbinger.svg" in text
    assert "img.shields.io/pypi/dm/pyharbinger" in text
    assert "img.shields.io/pypi/pyversions/pyharbinger.svg" in text
    assert "img.shields.io/github/stars/cefet-rj-dal/pyharbinger" in text
    assert "License-MIT" in text
    assert "Current package version" not in text
    assert "CEFET/RJ" not in text


def test_sibling_r_exported_algorithms_have_references():
    if not R_REPO_R_DIR.exists():
        pytest.skip("Sibling R harbinger checkout not present")
    r_files = sorted(R_REPO_R_DIR.glob("*.R"))
    if not r_files:
        pytest.skip("No R files found in sibling harbinger checkout")
    missing = []
    for path in r_files:
        if path.name in _R_UTILITY_EXEMPT:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except PermissionError:
            pytest.skip("Sibling R harbinger checkout not readable in current sandbox")
        if "@export" in text and "@references" not in text:
            missing.append(path.name)
    assert not missing, f"R exported algorithm files missing @references: {missing}"
