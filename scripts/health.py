"""Read resource use without scanning unrelated files."""
import shutil
from pathlib import Path
import psutil

root=Path(__file__).resolve().parents[1]
size=sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
print(f"Project: {size/1e6:.1f} MB | free disk: {shutil.disk_usage(root).free/1e9:.2f} GB | system RAM: {psutil.virtual_memory().percent:.1f}%")

