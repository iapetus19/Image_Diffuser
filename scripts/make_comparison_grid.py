from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

samples_dir = Path("outputs/samples")
prompts = ["street", "portrait", "scenery", "mech"]
ranks = ["r4", "r16"]

cell_size = 512
header_height = 40
label_col_width = 120

total_width = label_col_width + (cell_size * 2)
total_height = header_height + (cell_size * len(prompts))

grid = Image.new("RGB", (total_width, total_height), color=(24, 24, 27))
draw = ImageDraw.Draw(grid)

# Column headers
draw.text((label_col_width + cell_size // 2 - 40, 10), "Rank 4 (r=4)", fill=(255, 255, 255))
draw.text((label_col_width + cell_size + cell_size // 2 - 40, 10), "Rank 16 (r=16)", fill=(255, 255, 255))

for row_idx, prompt in enumerate(prompts):
    y = header_height + row_idx * cell_size
    draw.text((20, y + cell_size // 2 - 10), prompt.capitalize(), fill=(200, 200, 200))
    
    for col_idx, rank in enumerate(ranks):
        pattern = f"{rank}_lr1e-4_{prompt}_seed42.png"
        matches = list(samples_dir.glob(pattern))
        if matches:
            img = Image.open(matches[0]).resize((cell_size, cell_size))
            x = label_col_width + col_idx * cell_size
            grid.paste(img, (x, y))

out_path = Path("outputs/ablation_grid.png")
grid.save(out_path)
print(f"[Done] Comparison grid saved -> {out_path}")
