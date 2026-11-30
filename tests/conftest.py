import sys
from pathlib import Path

# Make the modules in src/ and the fixtures in tests/ importable.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
