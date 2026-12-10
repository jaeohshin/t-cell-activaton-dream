#!/usr/bin/env python3
"""Convert a markdown file to HTML shaped for Google Drive's Docs conversion.

Usage:  to_gdoc_html.py [SRC.md] [OUT.html]
Default: results/TCELL_ACTIVATION.md -> results/page/gdoc.html

Drive converts h1-h6, p, ul/ol, b, i, a and tables into native Docs formatting.
Figures are inlined as base64 PNG data URIs so the upload carries them.
Body text is tagged at 12pt so the imported doc reads at that size.
"""
import base64, pathlib, re, sys, html as H
import markdown

ROOT = pathlib.Path("/data/work/dream/results")
SRC = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "TCELL_ACTIVATION.md"
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "page/gdoc.html"

md = SRC.read_text(encoding="utf-8")


def figblock(m):
    alt, path = m.group(1), m.group(2)
    png = ROOT / path.replace(".svg", ".png")
    b64 = base64.b64encode(png.read_bytes()).decode()
    return "@@FIG@@%s@@%s@@" % (H.escape(alt), b64)


md = re.sub(r"!\[([^\]]*)\]\((figs/[^)]+)\)", figblock, md)

# python-markdown treats a list glued to the line above as a lazy continuation of
# that paragraph, which flattens reference lists. Give each list a blank line.
lines = md.split("\n")
fixed = []
for ln in lines:
    if re.match(r"^[-*+] ", ln) and fixed and fixed[-1].strip() and not re.match(r"^([-*+] |\s)", fixed[-1]):
        fixed.append("")
    fixed.append(ln)
md = "\n".join(fixed)
body = markdown.markdown(md, extensions=["tables", "sane_lists"])

# 12pt body text: Docs honours inline font-size on the imported elements.
body = re.sub(r"<(p|li|td|th)>", r'<\1 style="font-size:12pt;">', body)
body = re.sub(r"<(p|li|td|th) ", r'<\1 style="font-size:12pt;" ', body)


def marker(m):
    alt, b64 = m.group(1), m.group(2)
    return ('<p style="font-size:12pt;"><img src="data:image/png;base64,%s" alt="%s" width="680"></p>'
            % (b64, alt))


body = re.sub(r"@@FIG@@(.*?)@@(.*?)@@", marker, body, flags=re.S)

OUT.write_text(
    '<html><head><meta charset="utf-8"></head>'
    '<body style="font-family:Arial, sans-serif; font-size:12pt;">\n%s\n</body></html>' % body,
    encoding="utf-8")
print("wrote", OUT, OUT.stat().st_size, "bytes")
