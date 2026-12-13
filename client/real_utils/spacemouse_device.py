"""Open an exact SpaceMouse HID path with the matching model decoder."""
import pyspacemouse


def open_spacemouse_path(device_path):
    # PySpaceMouse 1.x otherwise chooses the first model even with path=.
    hid = next((dev for dev in pyspacemouse.Enumeration().find()
                if dev.path == device_path), None)
    if hid is None:
        raise ValueError(f"SpaceMouse HID path not found: {device_path}")
    name = next((name for name, spec in pyspacemouse.device_specs.items()
                 if (hid.vendor_id, hid.product_id) == tuple(spec.hid_id)), None)
    if name is None:
        raise ValueError(f"Unsupported SpaceMouse at HID path: {device_path}")
    return pyspacemouse.open(device=name, path=device_path)
