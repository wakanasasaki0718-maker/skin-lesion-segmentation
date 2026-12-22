"""Count which file format (mode) the 10,015 masks are saved in."""
from collections import Counter
import pandas as pd
from PIL import Image
df = pd.read_csv("split.csv")
modes = Counter(Image.open(p).mode for p in df["mask_path"])
print("Mask modes:", modes)
