"""Hand layout from the presented deck (Dec 2026), reapplied by postprocess.py after pandoc.

Keyed by slide title. title / caption: (x, y, cx, cy) in EMU for the title and figure-caption placeholders (None:
keep pandoc's). pics: one (xfrm, srcRect) per picture in order; a second entry duplicates the first picture with that
crop (a zoomed callout). boxes: free text boxes (p:sp XML, {id} filled in).
"""
LAYOUT = {'Clear fraction falls with footprint size': {'title': (365760, 109728, 8412480, 566928),
                                              'caption': None,
                                              'pics': [((317500, 711200, 8483600, 3238500), None)],
                                              'boxes': ['<p:sp><p:nvSpPr><p:cNvPr id="{id}" name="TextBox '
                                                        '5"></p:cNvPr><p:cNvSpPr '
                                                        'txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off '
                                                        'x="5269831" y="1017337"/><a:ext cx="2903621" '
                                                        'cy="646331"/></a:xfrm><a:prstGeom '
                                                        'prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr><p:txBody><a:bodyPr '
                                                        'wrap="square"><a:spAutoFit/></a:bodyPr><a:lstStyle/><a:p><a:r><a:rPr '
                                                        'lang="en-US" sz="1200" dirty="0"/><a:t>Strict = every pixel '
                                                        'clear; </a:t></a:r></a:p><a:p><a:r><a:rPr lang="en-US" '
                                                        'sz="1200" dirty="0"/><a:t>Lenient = “probably clear” '
                                                        'allowed;</a:t></a:r></a:p><a:p><a:r><a:rPr lang="en-US" '
                                                        'sz="1200" dirty="0"/><a:t>Buffer = strict plus a clear '
                                                        'one-pixel ring. </a:t></a:r><a:endParaRPr lang="en-US" '
                                                        'dirty="0"/></a:p></p:txBody></p:sp>',
                                                        '<p:sp><p:nvSpPr><p:cNvPr id="{id}" name="TextBox '
                                                        '6"></p:cNvPr><p:cNvSpPr '
                                                        'txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off '
                                                        'x="7347285" y="1889594"/><a:ext cx="1152880" '
                                                        'cy="307777"/></a:xfrm><a:prstGeom '
                                                        'prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr><p:txBody><a:bodyPr '
                                                        'wrap="none" '
                                                        'rtlCol="0"><a:spAutoFit/></a:bodyPr><a:lstStyle/><a:p><a:r><a:rPr '
                                                        'lang="en-US" sz="1400" dirty="0"/><a:t>ISCCP '
                                                        '(10km)</a:t></a:r></a:p></p:txBody></p:sp>']},
 'Clear skies peak in the morning over tropical forest': {'title': (365760, 0, 8412480, 566928),
                                                          'caption': (291015, 4570127, 8412480, 1024128),
                                                          'pics': [((0, 458053, 7262297, 4112074), None)],
                                                          'boxes': ['<p:sp><p:nvSpPr><p:cNvPr id="{id}" '
                                                                    'name="TextBox 5"></p:cNvPr><p:cNvSpPr '
                                                                    'txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off '
                                                                    'x="7170821" y="1404698"/><a:ext cx="2014086" '
                                                                    'cy="2246769"/></a:xfrm><a:prstGeom '
                                                                    'prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr><p:txBody><a:bodyPr '
                                                                    'wrap="square"><a:spAutoFit/></a:bodyPr><a:lstStyle/><a:p><a:pPr '
                                                                    'marL="342900" lvl="0" indent="-342900" '
                                                                    'rtl="0"><a:buFont '
                                                                    'typeface="+mj-lt"/><a:buAutoNum '
                                                                    'type="arabicPeriod"/></a:pPr><a:r><a:rPr '
                                                                    'lang="en-US" sz="1400" b="1" dirty="0"/><a:t>At '
                                                                    'least 8 distinct overpass '
                                                                    'days</a:t></a:r></a:p><a:p><a:pPr marL="342900" '
                                                                    'lvl="0" indent="-342900" rtl="0"><a:buFont '
                                                                    'typeface="+mj-lt"/><a:buAutoNum '
                                                                    'type="arabicPeriod"/></a:pPr><a:r><a:rPr '
                                                                    'lang="en-US" sz="1400" b="1" '
                                                                    'dirty="0"/><a:t>The 90 % bootstrap interval of '
                                                                    'the OCO-3 clear fraction is at most 20 '
                                                                    'percentage points wide</a:t></a:r><a:endParaRPr '
                                                                    'lang="en-US" sz="1400" '
                                                                    'dirty="0"/></a:p><a:p><a:pPr marL="342900" '
                                                                    'lvl="0" indent="-342900" rtl="0"><a:buFont '
                                                                    'typeface="+mj-lt"/><a:buAutoNum '
                                                                    'type="arabicPeriod"/></a:pPr><a:r><a:rPr '
                                                                    'lang="en-US" sz="1400" b="1" '
                                                                    'dirty="0"/><a:t>The median solar zenith angle '
                                                                    'is below 70°</a:t></a:r><a:endParaRPr '
                                                                    'lang="en-US" sz="1400" '
                                                                    'dirty="0"/></a:p></p:txBody></p:sp>']},
 'The model keeps the diurnal cycle; raw ABI does not': {'title': (365760, 109728, 8412480, 566928),
                                                         'caption': (365760, 4521708, 8412480, 1024128),
                                                         'pics': [((107377, 676655, 8742505, 3678777), None),
                                                                  ((2787571, 1780674, 1335250, 540863),
                                                                   '<a:srcRect l="3775" t="25868" r="88750" '
                                                                   'b="66937"/>')],
                                                         'boxes': []},
 'How accurate are the predicted probabilities?': {'title': None,
                                                   'caption': None,
                                                   'pics': [((1132972, 400665, 6150143, 4664601), None)],
                                                   'boxes': []},
 'Hourly P(clear) maps over the GeoCarb box (QF = 0 target)': {'title': None,
                                                               'caption': None,
                                                               'pics': [((617620, 676656, 8160619, 4377832), None)],
                                                               'boxes': ['<p:sp><p:nvSpPr><p:cNvPr id="{id}" '
                                                                         'name="TextBox 2"></p:cNvPr><p:cNvSpPr '
                                                                         'txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off '
                                                                         'x="48126" y="1740568"/><a:ext cx="590226" '
                                                                         'cy="369332"/></a:xfrm><a:prstGeom '
                                                                         'prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr><p:txBody><a:bodyPr '
                                                                         'wrap="none" '
                                                                         'rtlCol="0"><a:spAutoFit/></a:bodyPr><a:lstStyle/><a:p><a:r><a:rPr '
                                                                         'lang="en-US" '
                                                                         'dirty="0"/><a:t>2km</a:t></a:r></a:p></p:txBody></p:sp>',
                                                                         '<p:sp><p:nvSpPr><p:cNvPr id="{id}" '
                                                                         'name="TextBox 3"></p:cNvPr><p:cNvSpPr '
                                                                         'txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off '
                                                                         'x="37760" y="3649579"/><a:ext cx="590226" '
                                                                         'cy="369332"/></a:xfrm><a:prstGeom '
                                                                         'prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr><p:txBody><a:bodyPr '
                                                                         'wrap="none" '
                                                                         'rtlCol="0"><a:spAutoFit/></a:bodyPr><a:lstStyle/><a:p><a:r><a:rPr '
                                                                         'lang="en-US" '
                                                                         'dirty="0"/><a:t>7km</a:t></a:r></a:p></p:txBody></p:sp>']}}
