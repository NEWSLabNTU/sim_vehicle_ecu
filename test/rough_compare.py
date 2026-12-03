"""Scensim #25's closed-loop smooth-road set, scored: each manoeuvre of rough_plant.py under one
sim_vehicle_ecu checkout, its trace written as JSON lines (the friction estimate and every
actuation as float bits, the rough flag, the free wheels' mean square).

    python3 test/rough_compare.py <sim_vehicle_ecu checkout> <out.jsonl>

Run it once against main and once against the branch, then compare the files. Pure Python."""
import json
import math
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [sys.argv[1], str(HERE)]

import rough_plant as P  # noqa: E402


def bits(x):
    return struct.pack("<d", float(x)).hex()


cal = P.model3()
with open(sys.argv[2], "w") as out:
    for name, *_ in P.manoeuvres(cal):
        for k, car in enumerate(P.drive(cal, name)):
            est, act = car.ecu.estimator, car.act
            out.write(json.dumps({
                "m": name, "k": k, "friction": bits(est.friction),
                "act": [bits(x) for x in (*act.drive, *act.brake, act.tire_angle)],
                "rough": bool(getattr(est, "rough", False)),
                "rms_g": math.sqrt(getattr(est, "rough_ms", 0.0)) / P.G,
                "v": car.v, "x": car.x}) + "\n")
