"""
actuarial-pricing-predictive-modelling · src/figures.py

Sauvegarde des graphiques en PNG (livrable) et en SVG allégé (affiché dans le README).
L'allègement ne change pas le rendu : métadonnées retirées, coordonnées arrondies au dixième
de point, police déclarée une seule fois en CSS, groupes <g> sans attribut supprimés.
"""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
FONT = "Inter, 'DejaVu Sans', Arial, Helvetica, sans-serif"


def _unwrap_plain_groups(parent: ET.Element) -> None:
    """Remplace chaque <g> sans attribut par ses enfants (même ordre de dessin)."""
    i = 0
    while i < len(parent):
        child = parent[i]
        _unwrap_plain_groups(child)
        if child.tag == f"{{{SVG_NS}}}g" and not child.attrib:
            parent.remove(child)
            for j, grandchild in enumerate(list(child)):
                parent.insert(i + j, grandchild)
            i += len(child)
        else:
            i += 1


def compact_svg(path: Path) -> None:
    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", XLINK_NS)
    s = Path(path).read_text(encoding="utf-8")
    s = re.sub(r"<metadata>.*?</metadata>|<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"font-family: [^;\"]*", "", s)                                     # police -> CSS global
    s = re.sub(r'="([^"]*)"', lambda m: '="' + re.sub(r"(\d+\.\d)\d+", r"\1", m.group(1)) + '"', s)
    root = ET.fromstring(s.encode("utf-8"))
    for el in root.iter():
        if "id" in el.attrib and el.tag == f"{{{SVG_NS}}}g":
            del el.attrib["id"]
        style = el.attrib.get("style")
        if style is not None:
            style = re.sub(r"\s*;\s*$", "", re.sub(r";\s*;", ";", style)).strip()
            if style:
                el.attrib["style"] = style
            else:
                del el.attrib["style"]
    _unwrap_plain_groups(root)
    css = root.find(f".//{{{SVG_NS}}}style")
    if css is not None:
        css.text = (css.text or "") + f"text{{font-family: {FONT}}}"
    out = ET.tostring(root, encoding="unicode")
    out = re.sub(r">\s+<", "><", out)
    Path(path).write_text('<?xml version="1.0" encoding="utf-8"?>\n' + out + "\n", encoding="utf-8")


def save_figure(fig, assets_dir: Path, stem: str) -> None:
    """Enregistre assets/<stem>.png (150 dpi) et assets/<stem>.svg (allégé)."""
    assets_dir.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(assets_dir / f"{stem}.png", dpi=150)
    fig.savefig(assets_dir / f"{stem}.svg")
    compact_svg(assets_dir / f"{stem}.svg")
    plt.close(fig)
