"""Make custom-ref.pptx (pandoc reference deck) from pandoc's default.

Usage: pandoc -o DIR/ref.pptx --print-default-data-file reference.pptx; unzip it into DIR/ref; python make_ref.py DIR;
then zip DIR/ref back up (with [Content_Types].xml first) as custom-ref.pptx. The committed custom-ref.pptx is the result.
Sets Cambria/Calibri and the colour scheme, left-aligned titles, and two layouts: "Content with Caption" =
wide figure on top with the description below; "Two Content" = figure left, description right.
"""
import re, zipfile, os, sys
D = sys.argv[1]; R = os.path.join(D, "ref")
E = lambda inch: str(int(round(inch * 914400)))
def geom(x, y, w, h): return f'<a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(w)}" cy="{E(h)}"/>'
def rd(p): return open(os.path.join(R, p), encoding="utf-8").read()
def wr(p, s): open(os.path.join(R, p), "w", encoding="utf-8").write(s)

# theme: fonts + colours (navy / sky / amber, cloud study)
t = rd("ppt/theme/theme1.xml")
t = re.sub(r'(<a:majorFont><a:latin typeface=")[^"]*', r'\1Cambria', t)
t = re.sub(r'(<a:minorFont><a:latin typeface=")[^"]*', r'\1Calibri', t)
cols = dict(dk2="17324D", lt2="EAF1F7", accent1="0072B2", accent2="E69F00", accent3="009E73",
            accent4="56B4E9", accent5="5B6770", accent6="D55E00")
for k, v in cols.items():
    t = re.sub(rf'(<a:{k}><a:srgbClr val=")[0-9A-F]{{6}}', rf'\g<1>{v}', t, count=1)
wr("ppt/theme/theme1.xml", t)

# master: title left, bold navy; body sizes; placeholder geometry
m = rd("ppt/slideMasters/slideMaster1.xml")
def set_geom(xml, ph_regex, g):
    def f(mm):
        b = mm.group(0)
        if re.search(ph_regex, b):
            b = re.sub(r'<a:off[^>]*/><a:ext[^>]*/>', g, b, count=1)
        return b
    return re.sub(r'<p:sp>.*?</p:sp>', f, xml, flags=re.S)
m = set_geom(m, r'<p:ph type="title"', geom(0.4, 0.12, 9.2, 0.62))
m = set_geom(m, r'<p:ph type="body" idx="1"', geom(0.4, 0.85, 9.2, 4.45))
ts = re.search(r'<p:titleStyle>.*?</p:titleStyle>', m, re.S).group(0)
ts2 = ts.replace('algn="ctr"', 'algn="l"').replace('sz="3300"', 'sz="2400" b="1"').replace(
    '<a:schemeClr val="tx1"/>', '<a:schemeClr val="tx2"/>')
ts2 = ts2.replace('<a:spcBef><a:spcPct val="0"/></a:spcBef>', '<a:lnSpc><a:spcPct val="90000"/></a:lnSpc><a:spcBef><a:spcPct val="0"/></a:spcBef>')
m = m.replace(ts, ts2)
bs = re.search(r'<p:bodyStyle>.*?</p:bodyStyle>', m, re.S).group(0)
bs2 = bs
for old, new in (('sz="2400"', 'sz="1600"'), ('sz="2100"', 'sz="1400"'), ('sz="1800"', 'sz="1300"')):
    bs2 = bs2.replace(old, new, 1)
bs2 = bs2.replace('marL="342900" indent="-342900"', 'marL="228600" indent="-228600"', 1)
bs2 = bs2.replace('marL="685800" indent="-342900"', 'marL="457200" indent="-228600"', 1)
bs2 = bs2.replace('<a:spcBef><a:spcPct val="20000"/></a:spcBef>', '<a:spcBef><a:spcPts val="500"/></a:spcBef>')
m = m.replace(bs, bs2)
# hide date/footer placeholders' default geometry stays; nothing else
wr("ppt/slideMasters/slideMaster1.xml", m)

def lay(n, edits):
    p = f"ppt/slideLayouts/slideLayout{n}.xml"; s = rd(p)
    for ph, g, sizes in edits:
        def f(mm):
            b = mm.group(0)
            if re.search(ph, b):
                if '<a:off' in b:
                    b = re.sub(r'<a:off[^>]*/><a:ext[^>]*/>', g, b, count=1)
                else:
                    b = b.replace('<p:spPr/>', f'<p:spPr><a:xfrm>{g}</a:xfrm></p:spPr>')
                if sizes:
                    szs = iter(sizes)
                    b = re.sub(r'(<a:lvl\dpPr[^>]*>(?:(?!</a:lvl).)*?<a:defRPr[^>]*?)sz="\d+"',
                               lambda q: q.group(1) + f'sz="{next(szs, sizes[-1])}"', b, flags=re.S)
            return b
        s = re.sub(r'<p:sp>.*?</p:sp>', f, s, flags=re.S)
    wr(p, s)

# Content with Caption -> wide figure on top, description below
lay(8, [(r'<p:ph type="title"/>', geom(0.4, 0.12, 9.2, 0.62), ["2400"]),
        (r'<p:ph idx="1"/>', geom(0.3, 0.78, 9.4, 3.55), None),
        (r'<p:ph type="body" sz="half" idx="2"/>', geom(0.4, 4.36, 9.2, 1.12), ["1200", "1100", "1100"])])
# Two Content -> figure left, description right
lay(4, [(r'<p:ph sz="half" idx="1"/>', geom(0.3, 0.85, 5.75, 4.5), ["1300", "1200", "1100"]),
        (r'<p:ph sz="half" idx="2"/>', geom(6.2, 0.85, 3.5, 4.5), ["1300", "1200", "1100"])])
