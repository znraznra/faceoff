"""Resolve the B580's adapter for FFmpeg QSV.

Windows uses a DXGI adapter index; Linux uses a DRM render node. OpenVINO GPU.N
indices are a different namespace from both. Resolve by name/vendor
independently; never assume either GPU 0 is the discrete Arc.
"""

import sys
from functools import lru_cache
from pathlib import Path

INTEL_VENDOR = 0x8086
# sysfs has no marketing name, so map the profile's name to PCI device IDs.
INTEL_PCI_NAMES = {
    0xE20B: "Intel Arc B580",
    0xE20C: "Intel Arc B570",
}


def dxgi_adapters():
    if sys.platform != "win32":
        raise RuntimeError("The prepared B580 QSV profile currently targets Windows")
    import ctypes as c
    import uuid

    class Luid(c.Structure):
        _fields_ = [("low", c.c_uint32), ("high", c.c_int32)]

    class Desc(c.Structure):
        _fields_ = [
            ("description", c.c_wchar * 128),
            ("vendor", c.c_uint32),
            ("device", c.c_uint32),
            ("subsys", c.c_uint32),
            ("revision", c.c_uint32),
            ("video_memory", c.c_size_t),
            ("system_memory", c.c_size_t),
            ("shared_memory", c.c_size_t),
            ("luid", Luid),
            ("flags", c.c_uint32),
        ]

    def method(pointer, index, restype, *types):
        table = c.cast(pointer, c.POINTER(c.POINTER(c.c_void_p))).contents
        return c.WINFUNCTYPE(restype, c.c_void_p, *types)(table[index])

    factory = c.c_void_p()
    iid = (c.c_ubyte * 16).from_buffer_copy(
        uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le
    )
    dll = c.WinDLL("dxgi")
    create = dll.CreateDXGIFactory1
    create.argtypes = [c.c_void_p, c.POINTER(c.c_void_p)]
    create.restype = c.c_int32
    if create(c.byref(iid), c.byref(factory)) < 0:
        raise RuntimeError("Cannot enumerate DXGI adapters")
    result = []
    try:
        for index in range(32):
            adapter = c.c_void_p()
            hr = method(factory, 12, c.c_int32, c.c_uint32, c.POINTER(c.c_void_p))(
                factory, index, c.byref(adapter)
            )
            if hr & 0xFFFFFFFF == 0x887A0002:
                break
            if hr < 0:
                raise RuntimeError(f"DXGI adapter enumeration failed: {hr}")
            try:
                desc = Desc()
                if (
                    method(adapter, 10, c.c_int32, c.POINTER(Desc))(
                        adapter, c.byref(desc)
                    )
                    < 0
                ):
                    raise RuntimeError("Cannot read DXGI adapter identity")
                result.append(
                    {
                        "index": index,
                        "name": desc.description,
                        "vendor": desc.vendor,
                        "video_memory": desc.video_memory,
                    }
                )
            finally:
                method(adapter, 2, c.c_uint32)(adapter)
    finally:
        method(factory, 2, c.c_uint32)(factory)
    return result


def drm_render_nodes(sysfs_root="/sys/class/drm"):
    """Intel DRM render nodes on Linux, named via the PCI device ID table."""
    result = []
    for node in sorted(Path(sysfs_root).glob("renderD*")):
        try:
            vendor = int((node / "device/vendor").read_text().strip(), 16)
            device = int((node / "device/device").read_text().strip(), 16)
        except (OSError, ValueError):
            continue
        result.append(
            {
                "path": f"/dev/dri/{node.name}",
                "name": INTEL_PCI_NAMES.get(device, f"PCI {vendor:04x}:{device:04x}"),
                "vendor": vendor,
                "device": device,
            }
        )
    return result


def qsv_adapters():
    """Adapter inventory recorded by the verifier on either platform."""
    return dxgi_adapters() if sys.platform == "win32" else drm_render_nodes()


@lru_cache(maxsize=1)
def qsv_device_args():
    from utils.config_manager import config

    if sys.platform != "win32":
        return _linux_qsv_device_args(config)

    expected = config.get("runtime", "device_name_contains", default="B580")
    matches = [
        a
        for a in dxgi_adapters()
        if a["vendor"] == 0x8086 and expected.lower() in a["name"].lower()
    ]
    requested = config.get("streaming", "qsv_adapter")
    if requested is not None:
        matches = [a for a in matches if a["index"] == int(requested)]
    if len(matches) != 1:
        raise RuntimeError(
            f"Select exactly one Intel QSV adapter matching {expected!r}; found {matches}"
        )
    index = matches[0]["index"]
    return [
        "-init_hw_device",
        f"qsv=faceoff:hw,child_device={index},child_device_type=d3d11va",
        "-filter_hw_device",
        "faceoff",
    ]


def _linux_qsv_device_args(config):
    expected = config.get("runtime", "device_name_contains", default="B580")
    requested = config.get("streaming", "qsv_render_node")
    nodes = [n for n in drm_render_nodes() if n["vendor"] == INTEL_VENDOR]
    if requested is not None:
        matches = [n for n in nodes if n["path"] == str(requested)]
    else:
        matches = [n for n in nodes if expected.lower() in n["name"].lower()]
    if len(matches) != 1:
        raise RuntimeError(
            f"Select exactly one Intel QSV render node matching {expected!r}; "
            f"found {nodes}. Set streaming.qsv_render_node to override."
        )
    return [
        "-init_hw_device",
        f"qsv=faceoff:hw,child_device={matches[0]['path']},child_device_type=vaapi",
        "-filter_hw_device",
        "faceoff",
    ]
