"""Entry point for a generic RTSP IP camera node."""

from .base import run
from .sources import rtsp_source, rtsp_specs


def main(args=None):
    run("rtsp", rtsp_source, rtsp_specs(), args)


if __name__ == "__main__":
    main()
