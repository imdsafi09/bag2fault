"""Damage a good ROS 2 recording on purpose, to find out what breaks your SLAM."""

__version__ = "0.1.0"


class FaultError(Exception):
    """Something the user can fix. Shown without a traceback."""
