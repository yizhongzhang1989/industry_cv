"""Entry point for a generic USB camera node."""

from .base import run
from .sources import usb_source, usb_specs


def main(args=None):
    run("usb", usb_source, usb_specs(), args)


if __name__ == "__main__":
    main()
