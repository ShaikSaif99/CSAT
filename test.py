# test_import.py
import sys
from pathlib import Path
# ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.preprocessing import force_text_array

print("Imported force_text_array successfully.")
print("Sample output:", force_text_array([None, "Hello", "nan", "  test  "]))
