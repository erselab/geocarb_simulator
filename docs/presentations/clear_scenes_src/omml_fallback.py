"""Add an mc:Fallback to pandoc's a14:m math shapes so non-PowerPoint viewers show linear-text equations."""
import re
import xml.etree.ElementTree as ET

M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def lin(e):
    tag = e.tag.replace(M, "")
    kids = [c for c in e if not c.tag.endswith("Pr")]
    def ch(name):
        c = e.find(M + name)
        return lin(c) if c is not None else ""
    def grp(s):
        return s if len(s) <= 1 or re.fullmatch(r"[\w.]+", s) else f"({s})"
    if tag == "t":
        return e.text or ""
    if tag == "f":
        return f"{grp(ch('num'))}/{grp(ch('den'))}"
    if tag == "sSup":
        return f"{ch('e')}^{grp(ch('sup'))}"
    if tag == "sSub":
        return f"{ch('e')}_{grp(ch('sub'))}"
    if tag == "sSubSup":
        return f"{ch('e')}_{grp(ch('sub'))}^{grp(ch('sup'))}"
    if tag == "rad":
        return f"√{grp(ch('e'))}"
    if tag == "nary":
        pr = e.find(M + "naryPr"); c = pr.find(M + "chr") if pr is not None else None
        op = c.get(M + "val") if c is not None else "∫"
        sub, sup = ch("sub").strip("\u200b"), ch("sup").strip("\u200b")
        return op + (f"_{grp(sub)}" if sub else "") + (f"^{grp(sup)}" if sup else "") + " " + ch("e")
    if tag == "d":
        pr = e.find(M + "dPr"); b, en = "(", ")"
        if pr is not None:
            if pr.find(M + "begChr") is not None: b = pr.find(M + "begChr").get(M + "val", "")
            if pr.find(M + "endChr") is not None: en = pr.find(M + "endChr").get(M + "val", "")
        return b + ",".join(lin(c) for c in e.findall(M + "e")) + en
    if tag in ("acc", "bar"):
        return ch("e") + "\u0304"
    if tag == "func":
        return ch("fName") + " " + ch("e")
    return "".join(lin(c) for c in kids)


def math_to_run(frag):
    x = ET.fromstring('<w xmlns:a14="http://schemas.microsoft.com/office/drawing/2010/main" '
                      'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">' + frag + "</w>")
    txt = lin(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'<a:r><a:rPr i="1"/><a:t>{txt}</a:t></a:r>'


def add_fallbacks(s):
    def fix(m):
        block = m.group(0)
        if "<mc:Fallback" in block:
            return block
        ch = re.search(r"<mc:Choice[^>]*>(.*)</mc:Choice>", block, re.S).group(1)
        fb = re.sub(r"<a14:m>.*?</a14:m>", lambda q: math_to_run(q.group(0)), ch, flags=re.S)
        fb = re.sub(r"<m:oMathPara.*?</m:oMathPara>", "", fb, flags=re.S)
        return block.replace("</mc:AlternateContent>", f"<mc:Fallback>{fb}</mc:Fallback></mc:AlternateContent>")
    return re.sub(r"<mc:AlternateContent.*?</mc:AlternateContent>", fix, s, flags=re.S)
