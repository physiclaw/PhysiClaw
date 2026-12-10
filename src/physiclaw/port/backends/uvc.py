"""Control USB camera exposure and focus through IOKit on macOS.

The IOKit structures mirror the slot order of IOUSBDeviceStruct100 and
IOUSBInterfaceStruct100, including unused entries.

A successful USB transfer establishes only that the device answered. Firmware can
echo an ineffective setting, report different effective exposure in auto and manual
modes, or reset a setting when streaming restarts. Callers verify the result in
captured frames.
"""

import ctypes as C
import logging
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from _ctypes import CFuncPtr

log = logging.getLogger(__name__)

# COM interface UUIDs from IOCFPlugIn.h / IOUSBLib.h (frozen ABI).
_PLUGIN_IID = bytes.fromhex("c244e858109c11d491d40050e4c6426f")
_DEV_UC = bytes.fromhex("9dc7b7809ec011d4a54f000a27052861")
_DEV_IID = bytes.fromhex("5c8187d09ef311d48b45000a27052861")
_INTF_UC = bytes.fromhex("2d9786c69ef311d4ad51000a27052861")
_INTF_IID = bytes.fromhex("73c97ae89ef311d4b1d0000a27052861")

# USB / UVC protocol constants (USB Video Class spec 1.1 §4).
_USB_CLASS_VIDEO, _SUBCLASS_VIDEOCONTROL = 14, 1
_DONT_CARE = 0xFFFF
_SET_CUR, _GET_CUR, _GET_MIN, _GET_MAX, _GET_RES = 0x01, 0x81, 0x82, 0x83, 0x84
_CT_AE_MODE, _CT_EXPOSURE_ABS = 0x02, 0x04
# Focus controls, same camera terminal (UVC 1.1 §4.2.2.1): absolute
# position is 2 bytes, the continuous-AF toggle 1 byte. Fixed-focus
# cameras simply don't answer for them — `answers_focus` gates that.
_CT_FOCUS_ABS, _CT_FOCUS_AUTO = 0x06, 0x08
# bmRequestType: direction | class request | interface recipient.
_OUT, _IN = 0x21, 0xA1
# UVC terminal IDs vary. Require exact lengths for AE mode (1 byte) and exposure
# time (4 bytes) to reject processing units whose selectors control brightness
# and contrast (2 bytes each).
_CAMERA_TERMINAL_CANDIDATES = (1, 2, 3, 4)


_iokit: C.CDLL | None = None
_cf: C.CDLL | None = None


class _CFUUIDBytes(C.Structure):
    # 16 scalar fields, deliberately not `c_uint8 * 16`: ctypes mishandles
    # by-value structs that contain array fields on Darwin/arm64
    # (python/cpython#110190); flattened scalars take the safe path.
    _fields_ = [(f"b{i}", C.c_uint8) for i in range(16)]


class _FindInterfaceRequest(C.Structure):
    _fields_ = [
        ("bInterfaceClass", C.c_uint16),
        ("bInterfaceSubClass", C.c_uint16),
        ("bInterfaceProtocol", C.c_uint16),
        ("bAlternateSetting", C.c_uint16),
    ]


class _DevRequest(C.Structure):
    _fields_ = [
        ("bmRequestType", C.c_uint8),
        ("bRequest", C.c_uint8),
        ("wValue", C.c_uint16),
        ("wIndex", C.c_uint16),
        ("wLength", C.c_uint16),
        ("pData", C.c_void_p),
        ("wLenDone", C.c_uint32),
    ]


_KR = C.c_int32
_QI = C.CFUNCTYPE(C.c_int32, C.c_void_p, _CFUUIDBytes, C.POINTER(C.c_void_p))
_RELEASE = C.CFUNCTYPE(C.c_uint32, C.c_void_p)
_GET_U16 = C.CFUNCTYPE(_KR, C.c_void_p, C.POINTER(C.c_uint16))
_GET_U8 = C.CFUNCTYPE(_KR, C.c_void_p, C.POINTER(C.c_uint8))
_NOARG = C.CFUNCTYPE(_KR, C.c_void_p)
_ITER = C.CFUNCTYPE(
    _KR, C.c_void_p, C.POINTER(_FindInterfaceRequest), C.POINTER(C.c_uint32)
)
_CTRL = C.CFUNCTYPE(_KR, C.c_void_p, C.c_uint8, C.POINTER(_DevRequest))
_PAD = C.c_void_p  # vtable slot we never call


def _vtbl(
    *slots: "tuple[str, type[C.c_void_p | CFuncPtr]]",
) -> "list[tuple[str, type[C.c_void_p | CFuncPtr]]]":
    """COM object layout: _reserved + IUnknown triple + interface slots."""
    return [
        ("_reserved", _PAD),
        ("QueryInterface", _QI),
        ("AddRef", _PAD),
        ("Release", _RELEASE),
        *slots,
    ]


class _DeviceVtbl(C.Structure):
    # IOUSBDeviceStruct100, slots in IOUSBLib.h order.
    _fields_ = _vtbl(
        *[
            (n, _PAD)
            for n in (
                "CreateDeviceAsyncEventSource",
                "GetDeviceAsyncEventSource",
                "CreateDeviceAsyncPort",
                "GetDeviceAsyncPort",
                "USBDeviceOpen",
                "USBDeviceClose",
                "GetDeviceClass",
                "GetDeviceSubClass",
                "GetDeviceProtocol",
                "GetDeviceVendor",
                "GetDeviceProduct",
                "GetDeviceReleaseNumber",
                "GetDeviceAddress",
                "GetDeviceBusPowerAvailable",
                "GetDeviceSpeed",
                "GetNumberOfConfigurations",
                "GetLocationID",
                "GetConfigurationDescriptorPtr",
                "GetConfiguration",
                "SetConfiguration",
                "GetBusFrameNumber",
                "ResetDevice",
                "DeviceRequest",
                "DeviceRequestAsync",
            )
        ],
        ("CreateInterfaceIterator", _ITER),
    )


class _IntfVtbl(C.Structure):
    # IOUSBInterfaceStruct100, slots in IOUSBLib.h order.
    _fields_ = _vtbl(
        *[
            (n, _PAD)
            for n in (
                "CreateInterfaceAsyncEventSource",
                "GetInterfaceAsyncEventSource",
                "CreateInterfaceAsyncPort",
                "GetInterfaceAsyncPort",
            )
        ],
        ("USBInterfaceOpen", _NOARG),
        ("USBInterfaceClose", _NOARG),
        *[
            (n, _PAD)
            for n in (
                "GetInterfaceClass",
                "GetInterfaceSubClass",
                "GetInterfaceProtocol",
                "GetDeviceVendor",
                "GetDeviceProduct",
                "GetDeviceReleaseNumber",
                "GetConfigurationValue",
            )
        ],
        ("GetInterfaceNumber", _GET_U8),
        *[
            (n, _PAD)
            for n in (
                "GetAlternateSetting",
                "GetNumEndpoints",
                "GetLocationID",
                "GetDevice",
                "SetAlternateInterface",
                "GetBusFrameNumber",
            )
        ],
        ("ControlRequest", _CTRL),
    )


def _load() -> bool:
    global _iokit, _cf
    if _iokit is not None:
        return True
    try:
        iokit = C.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        cf = C.CDLL(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        )
    except OSError as exc:  # not macOS, or a very stripped system
        log.info("IOKit unavailable: %s", exc)
        return False
    cf.CFUUIDGetConstantUUIDWithBytes.restype = C.c_void_p
    cf.CFUUIDGetConstantUUIDWithBytes.argtypes = [C.c_void_p] + [C.c_uint8] * 16
    iokit.IOServiceMatching.restype = C.c_void_p
    iokit.IOServiceMatching.argtypes = [C.c_char_p]
    iokit.IOServiceGetMatchingServices.argtypes = [
        C.c_uint32,
        C.c_void_p,
        C.POINTER(C.c_uint32),
    ]
    iokit.IOIteratorNext.restype = C.c_uint32
    iokit.IOIteratorNext.argtypes = [C.c_uint32]
    iokit.IOObjectRelease.argtypes = [C.c_uint32]
    iokit.IOCreatePlugInInterfaceForService.argtypes = [
        C.c_uint32,
        C.c_void_p,
        C.c_void_p,
        C.POINTER(C.POINTER(C.POINTER(C.c_void_p))),
        C.POINTER(C.c_int32),
    ]
    iokit.IODestroyPlugInInterface.argtypes = [C.POINTER(C.POINTER(C.c_void_p))]
    # Publish only a fully loaded/configured pair. A partial load must
    # remain retryable instead of skipping initialization next time.
    _cf, _iokit = cf, iokit
    return True


def _cfuuid(raw: bytes) -> int | None:
    if _cf is None:  # unreachable: camera_terminal() gates on _load()
        raise RuntimeError("CoreFoundation not loaded")
    address: int | None = _cf.CFUUIDGetConstantUUIDWithBytes(None, *raw)
    return address


def _uuid_struct(raw: bytes) -> _CFUUIDBytes:
    return _CFUUIDBytes(*raw)


type _ComInterface[VTable: C.Structure] = C._Pointer[C._Pointer[VTable]]


def _call[VTable: C.Structure](
    ptr: "_ComInterface[VTable]", name: str, *args: object
) -> int:
    return int(getattr(ptr.contents.contents, name)(C.cast(ptr, C.c_void_p), *args))


def _com_interface[VTable: C.Structure](
    service: int, uc_uuid: bytes, iid: bytes, vtbl_type: type[VTable]
) -> "_ComInterface[VTable] | None":
    """service -> intermediate plug-in -> QueryInterface -> typed COM ptr."""
    if _iokit is None:  # unreachable: camera_terminal() gates on _load()
        raise RuntimeError("IOKit not loaded")
    plug = C.POINTER(C.POINTER(C.c_void_p))()
    score = C.c_int32()
    kr = _iokit.IOCreatePlugInInterfaceForService(
        service, _cfuuid(uc_uuid), _cfuuid(_PLUGIN_IID), C.byref(plug), C.byref(score)
    )
    if kr != 0 or not plug:
        return None
    # Every COM object shares the IUnknown header, so any vtbl works for QI.
    obj = C.cast(plug, C.POINTER(C.POINTER(_DeviceVtbl)))
    out = C.c_void_p()
    hr = obj.contents.contents.QueryInterface(
        C.cast(obj, C.c_void_p), _uuid_struct(iid), C.byref(out)
    )
    _iokit.IODestroyPlugInInterface(plug)
    if hr != 0 or not out.value:
        return None
    return C.cast(out.value, C.POINTER(C.POINTER(vtbl_type)))


def _video_control_interfaces() -> list[_ComInterface[_IntfVtbl]]:
    """One COM interface pointer per USB device that has a VideoControl
    interface. IOUSBHostDevice is the registry class on 10.15+; the
    IOUSBDevice fallback covers older systems (never both — on modern
    macOS they alias the same devices and would double-count)."""
    if _iokit is None:  # unreachable: camera_terminal() gates on _load()
        raise RuntimeError("IOKit not loaded")
    for cls in (b"IOUSBHostDevice", b"IOUSBDevice"):
        found = []
        it = C.c_uint32()
        if (
            _iokit.IOServiceGetMatchingServices(
                0, _iokit.IOServiceMatching(cls), C.byref(it)
            )
            != 0
        ):
            continue
        while svc := _iokit.IOIteratorNext(it.value):
            dev = _com_interface(svc, _DEV_UC, _DEV_IID, _DeviceVtbl)
            _iokit.IOObjectRelease(svc)
            if dev is None:
                continue
            req = _FindInterfaceRequest(
                _USB_CLASS_VIDEO, _SUBCLASS_VIDEOCONTROL, _DONT_CARE, _DONT_CARE
            )
            i_it = C.c_uint32()
            kr = _call(dev, "CreateInterfaceIterator", C.byref(req), C.byref(i_it))
            vc_svc = _iokit.IOIteratorNext(i_it.value) if kr == 0 else 0
            if kr == 0:
                _iokit.IOObjectRelease(i_it.value)
            _call(dev, "Release")
            if not vc_svc:
                continue
            intf = _com_interface(vc_svc, _INTF_UC, _INTF_IID, _IntfVtbl)
            _iokit.IOObjectRelease(vc_svc)
            if intf is not None:
                found.append(intf)
        _iokit.IOObjectRelease(it.value)
        if found:
            return found
    return []


class CameraTerminal:
    """One UVC camera's Camera Terminal (UVC 1.1 §4.2.2.1) — the entity
    holding the exposure and focus controls. Obtain via
    `camera_terminal`."""

    def __init__(self, intf: "_ComInterface[_IntfVtbl]") -> None:
        self._lock = threading.Lock()
        self._intf: _ComInterface[_IntfVtbl] | None = intf
        self._terminal = _CAMERA_TERMINAL_CANDIDATES[0]
        self._range: tuple[int | None, int | None] | None = None
        self._focus_support: bool | None = None  # probed lazily, cached
        ifnum = C.c_uint8()
        kr = _call(intf, "GetInterfaceNumber", C.byref(ifnum))
        if kr != 0:
            raise OSError(f"UVC GetInterfaceNumber failed: {kr}")
        self._ifnum = ifnum.value
        # Best-effort: instantiates the control pipe on some stacks. A
        # kIOReturnExclusiveAccess refusal (Apple's driver holds the
        # interface) is expected and harmless — pipe-0 control requests
        # go through regardless (measured on real hardware).
        self._opened = _call(intf, "USBInterfaceOpen") == 0

    def close(self) -> None:
        """Release the control interface before rediscovering a reconnected device."""
        with self._lock:
            intf, self._intf = self._intf, None
            if intf is None:
                return
            try:
                if self._opened:
                    _call(intf, "USBInterfaceClose")
            finally:
                _call(intf, "Release")

    def _request(
        self, direction: int, request: int, selector: int, data: bytearray
    ) -> bool:
        """Return True only if the device completes the full USB control transfer.

        Discovery also uses the byte count to distinguish camera controls from
        unrelated selectors with different lengths.
        """
        # Reconnect may close the cached interface while another caller
        # probes capabilities. Never release a COM pointer during its I/O.
        with self._lock:
            if self._intf is None:
                return False
            buf = (C.c_uint8 * len(data)).from_buffer(data)
            req = _DevRequest(
                direction,
                request,
                selector << 8,
                (self._terminal << 8) | self._ifnum,
                len(data),
                C.cast(buf, C.c_void_p),
                0,
            )
            kr = _call(self._intf, "ControlRequest", 0, C.byref(req))
            return kr == 0 and int(req.wLenDone) == len(data)

    def _get(self, request: int, selector: int, length: int) -> int | None:
        data = bytearray(length)
        if not self._request(_IN, request, selector, data):
            return None
        return int.from_bytes(data, "little")

    def _set(self, selector: int, value: int, length: int) -> bool:
        return self._request(
            _OUT, _SET_CUR, selector, bytearray(value.to_bytes(length, "little"))
        )

    def _answers_exposure(self) -> bool:
        """Both exposure controls answer at the current terminal id, with
        their exact camera-terminal byte sizes."""
        return (
            self._get(_GET_CUR, _CT_AE_MODE, 1) is not None
            and self._get(_GET_CUR, _CT_EXPOSURE_ABS, 4) is not None
        )

    def probe(self) -> bool:
        """Select the first terminal that answers both exposure reads at the expected
        lengths. Return False if none does.
        """
        for terminal in _CAMERA_TERMINAL_CANDIDATES:
            self._terminal = terminal
            if self._answers_exposure():
                if terminal != _CAMERA_TERMINAL_CANDIDATES[0]:
                    log.info("UVC camera terminal at entity id %d", terminal)
                return True
        return False

    def set_auto(self) -> bool:
        """Firmware auto-exposure: mode 8 (aperture priority, the usual
        UVC "auto"), falling back to 2 (full auto) where unsupported."""
        return self._set(_CT_AE_MODE, 8, 1) or self._set(_CT_AE_MODE, 2, 1)

    def answers_focus(self) -> bool:
        """Return whether both focus controls answered reads of the expected size.

        The result is cached for this terminal. It does not establish that the lens
        moved.
        """
        if self._focus_support is None:
            self._focus_support = (
                self._get(_GET_CUR, _CT_FOCUS_AUTO, 1) is not None
                and self._get(_GET_CUR, _CT_FOCUS_ABS, 2) is not None
            )
        return self._focus_support

    def lock_focus(self) -> bool:
        """Request a focus hold and report whether the control writes succeeded.

        If the camera reports a position, reapply it after disabling autofocus. If
        the read fails, only disable autofocus. The caller checks sharpness in the
        captured image.
        """
        cur = self.read_focus()
        if cur is None:
            return self._set(_CT_FOCUS_AUTO, 0, 1)
        return self.apply_focus(cur)

    def unlock_focus(self) -> bool:
        """Hand the lens back to continuous autofocus."""
        return self._set(_CT_FOCUS_AUTO, 1, 1)

    def read_focus(self) -> int | None:
        """Return the reported focus position in device units, or None if the read
        fails.

        Some cameras return a stale register value even when the lens has moved.
        """
        return self._get(_GET_CUR, _CT_FOCUS_ABS, 2)

    def focus_range(self) -> tuple[int, int, int] | None:
        low = self._get(_GET_MIN, _CT_FOCUS_ABS, 2)
        high = self._get(_GET_MAX, _CT_FOCUS_ABS, 2)
        step = self._get(_GET_RES, _CT_FOCUS_ABS, 2)
        if low is None or high is None or step is None or high < low or step <= 0:
            return None
        return low, high, step

    def apply_focus(self, position: int) -> bool:
        """Disable autofocus and request an absolute focus position in device units.

        Return True if both writes succeed. A position outside the unsigned
        16-bit range returns False without changing autofocus. If the position
        write fails, this method does not re-enable autofocus.
        """
        if not 0 <= position <= 0xFFFF:
            return False
        if not self._set(_CT_FOCUS_AUTO, 0, 1):
            return False
        return self._set(_CT_FOCUS_ABS, position, 2)

    def set_manual(self, ticks: int) -> bool:
        """Request manual exposure in 100-microsecond ticks and report whether both
        writes succeeded.

        The value is at least one tick and is clamped when the device provides a
        usable range.
        """
        if not self._set(_CT_AE_MODE, 1, 1):
            return False
        if self._range is None:
            self._range = (
                self._get(_GET_MIN, _CT_EXPOSURE_ABS, 4),
                self._get(_GET_MAX, _CT_EXPOSURE_ABS, 4),
            )
        lo, hi = self._range
        if lo is not None and hi is not None and lo <= hi:
            ticks = max(lo, min(hi, ticks))
        return self._set(_CT_EXPOSURE_ABS, max(1, ticks), 4)


def camera_terminal() -> CameraTerminal | None:
    """Return an open control channel for an unambiguous camera, or None.

    OpenCV and IOKit need not enumerate cameras in the same order. Only one
    VideoControl interface may be present, and its terminal must answer both
    exposure reads. The caller closes the returned channel.
    """
    if not _load():
        return None
    interfaces = _video_control_interfaces()
    if len(interfaces) != 1:
        if len(interfaces) > 1:
            log.info(
                "UVC camera control off: %d UVC devices on the bus "
                "(need exactly 1 to match OpenCV's camera unambiguously)",
                len(interfaces),
            )
        for intf in interfaces:
            _call(intf, "Release")
        return None
    try:
        channel = CameraTerminal(interfaces[0])
    except OSError as exc:
        log.info("UVC camera control off: %s", exc)
        _call(interfaces[0], "Release")
        return None
    if not channel.probe():
        log.info("UVC camera control off: device doesn't answer for exposure")
        channel.close()
        return None
    return channel
