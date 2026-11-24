import json
import math
from pathlib import Path

from assistance_model import infer

model = json.loads(Path(__file__).with_name("model.json").read_text(encoding="utf-8"))
window = {
    "sample_rate_hz": 25,
    "green_ppg": [12000 + 25 * math.sin(i * math.tau * 1.25 / 25) for i in range(750)],
    "acc_xyz": [[0, 0, 1] for _ in range(750)],
}
print(json.dumps(infer(model, window), indent=2))
