# Fraimic Upload: Home Assistant app

> [!NOTE]
> Vibe coded, not made or maintained by Fraimic. A companion to
> [ha-fraimic](https://github.com/klaptafel/ha-fraimic), not a
> replacement for it -- that integration's entities, sensors, and
> services keep working exactly as before. This app talks to the frame
> directly over the network; it doesn't go through Home Assistant at all.

A single page to upload a photo straight from your phone or computer to a
Fraimic E-Ink Canvas frame, instead of having to put it in a Home Assistant
media folder first.

## Installation

This is a Home Assistant **app (add-on)**, not a Marketplace/HACS
integration -- a different mechanism:

1. Go to **Settings → Apps/Add-ons → Add-on store → ⋮ → Repositories**.
2. Enter `https://github.com/klaptafel/fraimic-upload` and click **Add**.
3. Find **Fraimic Upload** and install it, then start it.

## Using it

Open the add-on's **Web UI** from Home Assistant's sidebar, or bookmark
`http://<your-home-assistant-host>:8099` directly on your phone -- no
Home Assistant login needed for that second route, by design, so it's a
quick one-tap bookmark for "upload a photo to the frame".

First time: click **Scan network** to find your frame automatically, or
type its IP/hostname in yourself. After that, choose a photo, optionally
expand **Advanced** to change fit/dithering/orientation, and press
**Upload**.

## Why this needs host networking

The add-on scans your local network's `/24` to find the frame, the same
way `ha-fraimic`'s own config flow does. That only works if the add-on
sees your real home network, not an isolated Docker network -- hence
`host_network: true` in its config, and why it's also reachable directly
on port 8099 without going through Home Assistant's own ingress/login.

## Relationship to ha-fraimic

All of the actual frame-communication and image-conversion logic here
(`bin_layouts.py`, `frame_types.py`, `image_converter.py`, and the ported
`frame_api.py`/`discovery.py`) is the same logic
[ha-fraimic](https://github.com/klaptafel/ha-fraimic) uses for its own
media-player-based sending, kept here as its own, independent copy --
not a shared dependency, not a replacement. If you change the panel
geometry, dithering palette, or API error codes in one project, check
whether the other needs the same change.
