"""Side-by-side point-splat sheet: CUDA oracle outputs next to the Swift port's, four azimuths per row.

    python compare_sheet.py <sheet.jpg> <glb>=<label> [<glb>=<label> ...]

Reuses DEV/Direct3DV3Oracle/tools/render.py (pass its folder in PYTHONPATH).
"""
import sys
from PIL import Image
from render import row, S

out, pairs = sys.argv[1], [a.split('=', 1) for a in sys.argv[2:]]
rows = [row(p, label) for p, label in pairs]
sheet = Image.new('RGB', (S * 4, S * len(rows)), 'white')
for i, r in enumerate(rows):
    sheet.paste(r, (0, i * S))
sheet.save(out, quality=88)
print('wrote', out, sheet.size)
