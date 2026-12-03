# sim_vehicle_ecu: a simulated car's onboard computers (VCU, brake module with ABS, TC and ESC,
# power steering), below its vehicle interface. Pure Python, the standard library only.

default:
    @just --list

# The unit tests (no simulator, no ROS)
test:
    python3 -m pytest -q -p no:cacheprovider -m "not perf" test

# The wall-clock speed checks `just test` leaves out (marked perf; scensim issue 237): run them
# on an idle host
perf:
    python3 -m pytest -q -p no:cacheprovider -m perf test

# The tests, then lint (ruff F: pyflakes over the repository)
check: test
    ruff check --isolated --select F .
