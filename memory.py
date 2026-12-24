"""Control for number of calls and inputs while changing model residency."""
import json
import subprocess
import sys
from pathlib import Path

from bench import CPU, MODELS
from experiment import peak


def sample(mode):
    cpu = CPU(Path('../TraceFAQ/edge_models'))
    sequence = list(MODELS)*12 if mode != 'grouped' else [m for m in MODELS for _ in range(12)]
    readings = [peak()]
    for model in sequence:
        if model not in cpu.sessions:
            cpu.load(model, 2 if mode == 'dual' else 1)
        cpu.infer(dict(model=model, text='云盘满了无法上传'))
        readings.append(peak())
    return readings


if __name__ == '__main__':
    if len(sys.argv) > 1:
        print(json.dumps(sample(sys.argv[1])))
    else:
        modes = ['alternate', 'grouped', 'dual']
        results = {m: [] for m in modes}
        for i in range(6):
            for mode in modes:
                results[mode].append(json.loads(subprocess.check_output([sys.executable, __file__, mode])))
            modes = modes[1:]+modes[:1]
        Path('memory.json').write_text(json.dumps(results))
