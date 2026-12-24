import json
import shutil
from pathlib import Path

sh = Path("outputs/showcase")
cricket_dir = Path("outputs/showcase_cricket")
cricket_dir.mkdir(parents=True, exist_ok=True)

for fname in ["base.png", "r4.png", "r16.png", "hm_r4.png", "hm_r16.png"]:
    if (sh / fname).exists():
        shutil.copy(sh / fname, cricket_dir / fname)

print("✓ Backed up Cricketer Img2Img run to outputs/showcase_cricket/!")
