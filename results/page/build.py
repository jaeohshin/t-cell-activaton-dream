#!/usr/bin/env python3
"""Assemble the TCELL_ACTIVATION.md document into a standalone artifact page."""
import pathlib, re

HERE = pathlib.Path(__file__).parent
MD = (HERE.parent / "TCELL_ACTIVATION.md").read_text(encoding="utf-8")
assert "</script" not in MD

TPL = (HERE / "index.tpl.html").read_text(encoding="utf-8")
out = TPL.replace("<!--MARKDOWN-->", MD)
(HERE / "index.html").write_text(out, encoding="utf-8")
print("wrote", HERE / "index.html", len(out), "bytes")
