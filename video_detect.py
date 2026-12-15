
"""Video-detection shortcut; all options are also available in detect.py."""

import sys

from detect import main

if "--source" not in sys.argv:
    sys.argv.extend(["--source", "test_underwater.mp4"])

main()
