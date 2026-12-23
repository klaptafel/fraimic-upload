"""Constants for talking to a Fraimic frame directly, no Home Assistant.

Ported from ha-fraimic's own custom_components/fraimic/const.py: only the
plain values actually needed here, not the voluptuous service schemas
(those are Home Assistant service definitions, not relevant to this app).
"""
from __future__ import annotations

DEFAULT_TIMEOUT = 10
# Short timeout used while probing candidate addresses during discovery --
# a dead host needs to fail fast, not hang for the normal 10s (see
# discovery.scan_subnet, used to check up to 254 addresses concurrently).
DISCOVERY_PROBE_TIMEOUT = 1

# API endpoints (relative to http://<host>)
EP_INFO = "/api/info"
EP_BATTERY = "/api/battery"
EP_IMAGE = "/api/image"
# An HTML admin page (not JSON) -- see frame_api.get_info_page for why we
# scrape it (panel size isn't exposed anywhere in the JSON API).
EP_INFO_PAGE = "/info"

# "none": nearest-color only, hard edges, banding on gradients.
# "floyd_steinberg": common error-diffusion dither, fast.
# "atkinson": the algorithm fraimic_bin_converter itself uses -- closest
# match to the original tool's output, and this app's default (same as
# ha-fraimic's own default for the media-browser flow).
DITHER_MODES = (
    "none",
    "floyd_steinberg",
    "atkinson",
    "ordered",
    "burkes",
    "stucki",
    "sierra",
    "sierra_lite",
    "jarvis_judice_ninke",
)

# "fit" (CSS object-fit: contain): show the whole image, pad with black.
# "fill" (CSS object-fit: cover): fill the frame, cropping overflow.
FIT_MODES = ("fit", "fill")

DEFAULT_FIT = "fill"
DEFAULT_DITHER = "atkinson"

DEVICE_ORIENTATIONS = ("portrait", "landscape")
DEFAULT_DEVICE_ORIENTATION = "portrait"

# Image-enhancement sliders, exposed in the UI so a dithering-quality
# comparison against real hardware can be dialed in directly instead of
# needing a code change + update each time. 1.0 means "as shot" for all
# three (Pillow's ImageEnhance convention).
#
# The default brightness is boosted above 1.0 because the e-ink panel
# reproduces a given photo noticeably darker in person than the same
# photo on a backlit screen or in a photo taken of the panel -- confirmed
# against real hardware, including on a photo that was already bright and
# evenly lit, so this isn't about compensating for dark source photos.
DEFAULT_BRIGHTNESS = 1.5
DEFAULT_CONTRAST = 1.0
DEFAULT_SATURATION = 1.0
ENHANCEMENT_MIN = 0.5
ENHANCEMENT_MAX = 1.5

# How often the resend guard checks each frame -- matches ha-fraimic's own
# coordinator poll interval, which its resend_guard.py piggybacks on for
# the same reason: no point polling faster than the frame is likely to
# actually be reachable for.
RESEND_GUARD_POLL_INTERVAL = 300

# The frame only wakes on its own schedule or a physical tap -- never on
# an incoming request -- so a send that fails because it's asleep right
# now can't be fixed by retrying quickly (see frame_api.upload_image's own
# short retry, for a genuine transient hiccup while already awake).
# Instead, keep retrying at this interval until it happens to wake on its
# own, up to this total budget, before giving up -- values ported
# unchanged from ha-fraimic's own media_player.py, already proven there.
WAKE_WAIT_TIMEOUT_SECONDS = 600
WAKE_WAIT_INTERVAL_SECONDS = 30

# How many activity log entries to keep in total (across every frame)
# before the oldest start falling off.
ACTIVITY_LOG_MAX_ENTRIES = 200
# How many of those to actually return to the Activity dialog -- the
# dialog shows the most recent slice, not the full backlog.
ACTIVITY_LOG_DISPLAY_LIMIT = 50
