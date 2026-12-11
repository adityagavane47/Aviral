"""Aviral: learned optical-flow frame interpolation for geostationary IR imagery."""

# One fixed brightness-temperature scale for every satellite, frame and method.
# (Scaling each frame by its own percentiles makes brightness flicker between frames.)
BT_MIN = 180.0  # K, coldest overshooting cloud tops
BT_MAX = 330.0  # K, hottest desert surface
BT_SPAN = BT_MAX - BT_MIN


def normalise(bt):
    """Kelvin -> 0..1"""
    return (bt - BT_MIN) / BT_SPAN


def denormalise(x):
    """0..1 -> Kelvin"""
    return x * BT_SPAN + BT_MIN
