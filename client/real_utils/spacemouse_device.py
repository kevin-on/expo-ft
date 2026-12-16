"""SpaceMouse selection shared by teleop, collection and intervention."""
from copy import deepcopy

import pyspacemouse


AXIS_INPUT_TIMEOUT = 1.0


def open_spacemouse(device_number=0, device_path=None, device_model=None):
    if device_path is None:
        if device_model is not None:
            raise ValueError("A SpaceMouse decoder override requires an exact HID path")
        names = pyspacemouse.list_devices()
        if not names:
            raise RuntimeError("No supported SpaceMouse found")
        # PySpaceMouse 1.x silently falls back to device 0 for an invalid index.
        name = names[0]
        count = names.count(name)
        if not 0 <= device_number < count:
            raise ValueError(f"Device {device_number} is unavailable; {count} {name} device(s) found")
        device = pyspacemouse.open(device=name, DeviceNumber=device_number)
        if device is None:
            raise RuntimeError("Failed to open SpaceMouse")
        return device

    hid = next((dev for dev in pyspacemouse.Enumeration().find()
                if dev.path == device_path), None)
    if hid is None:
        raise ValueError(f"SpaceMouse HID path not found: {device_path}")
    name = next((name for name, spec in pyspacemouse.device_specs.items()
                 if (hid.vendor_id, hid.product_id) == tuple(spec.hid_id)), None)
    if name is None:
        raise ValueError(f"Unsupported SpaceMouse at HID path: {device_path}")
    if device_model is not None:
        if device_model not in pyspacemouse.device_specs:
            raise ValueError(f"Unsupported SpaceMouse model: {device_model}")
        # The receiver's USB ID describes the receiver, not the paired mouse.
        name = device_model
    # open(device=..., path=...) still searches for a matching USB product ID in 1.x.
    device = deepcopy(pyspacemouse.device_specs[name])
    device.device = hid
    device.open()
    hid.set_nonblocking(True)
    return device
