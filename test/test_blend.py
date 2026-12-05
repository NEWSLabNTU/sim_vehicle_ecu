"""The friction brakes lead the regen fade (scensim issue 222): `regen_blend_lead`, the spec's
brakes.blending.lead. Without it the friction brakes take over the faded regen through the
hydraulics' dead time and lag, later than the motor gives it up, and a stop through 3 to 1 m/s
brakes less than asked; with the lead (the hydraulics' lag less the motor's) the two hand over
at once. A lead of 0.0 is today's car to the last bit."""
import gzip
import json
import sys
from pathlib import Path

import pytest

from sim_vehicle_ecu.calibration import Calibration

import blend_stop as S
from test_calibration import MODEL3

# Today's car's stops (blend_stop.py, sim_vehicle_ecu 99505b05, before the lead existed; the
# brake floor on a let-off brake only since scensim #167). Python 3.12's sum() is compensated
# (batch.py), so the last bits are 3.10's.
TODAY = {
    -1.0: "4a76150c7724f2551e48115db351ba3df039d68f3ecfe21e0c8bc4e629e0361c",
    -2.5: "7afbdc15aa67e739086755433fc4251dcd765e66ff651acd574d7830acc76d8d",
    -4.0: "3536f3333a16b021a603a22875ac8409051b0ae1dd68f6917380f1db08fa36b0",
}
EXACT = sys.version_info < (3, 12)
LEAD = 0.10   # the Model 3's: dead time 0.08 + pressure lag 0.06 - the motor's lag 0.04


def deficit_in_fade(trace, request):
    """The largest shortfall (m/s^2) of the car's deceleration against the request while it
    crosses the fade band (3 to 1 m/s)."""
    return max(-request + a for _, v, a, _, _ in trace if 1.0 <= v <= 3.0)


def test_a_spec_without_the_key_has_no_lead():
    assert Calibration.from_spec(MODEL3).regen_blend_lead == 0.0
    assert Calibration().regen_blend_lead == 0.0


def test_the_spec_key_is_the_lead():
    doc = {**MODEL3, "brakes": {**MODEL3["brakes"], "blending": {"lead": LEAD}}}
    assert Calibration.from_spec(doc).regen_blend_lead == LEAD


@pytest.mark.skipif(not EXACT, reason="the fingerprints are Python 3.10's sums")
@pytest.mark.parametrize("request_", S.REQUESTS)
def test_no_lead_is_todays_car_to_the_last_bit(request_):
    assert S.fingerprint(S.stop(request_)) == TODAY[request_]
    assert S.fingerprint(S.stop(request_, Calibration(regen_blend_lead=0.0))) == TODAY[request_]


@pytest.mark.parametrize("request_", S.REQUESTS)
def test_no_lead_is_todays_car_on_any_python(request_):
    # The fingerprint above holds on 3.10 only (its sums); this holds the lead 0.0 to today's
    # stop, stored as numbers (data/blend_today.json.gz, written under 3.10 with the lead 0.0
    # while the fingerprints held), within 1e-12 relative, on every Python.
    data = json.loads(gzip.open(Path(__file__).parent / "data/blend_today.json.gz").read())
    want = data["stops"][str(request_)]
    got = [[v, a, *d, *b] for _, v, a, d, b in S.stop(request_, Calibration(regen_blend_lead=0.0))]
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g == pytest.approx(w, rel=1e-12, abs=1e-9)


def test_without_the_lead_the_fade_brakes_short():
    # issue 222's finding, as the harness shows it: at -4.0 the car falls 0.3 m/s^2 short
    assert deficit_in_fade(S.stop(-4.0), -4.0) > 0.3


@pytest.mark.parametrize("request_", S.REQUESTS)
def test_with_the_lead_the_fade_brakes_as_asked(request_):
    trace = S.stop(request_, Calibration(regen_blend_lead=LEAD))
    assert abs(deficit_in_fade(trace, request_)) < 0.15
    # and it does not overbrake there either
    assert min(-request_ + a for _, v, a, _, _ in trace if 1.0 <= v <= 3.0) > -0.15


def test_the_lead_changes_nothing_above_the_fade():
    a = S.stop(-4.0)
    b = S.stop(-4.0, Calibration(regen_blend_lead=LEAD))
    # the lead reaches LEAD x 4 m/s^2 = 0.4 m/s ahead: above 3.4 m/s both cars are one car
    above = [(x, y) for x, y in zip(a, b) if x[1] > 3.0 + 4.0 * LEAD + 0.05]
    assert above and all(x == y for x, y in above)
