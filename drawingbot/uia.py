"""Lightweight Windows UI Automation queries for Microsoft Paint via ctypes."""

import ctypes
import ctypes.wintypes as wt

from .config import PAINT_PALETTE

_ole32 = ctypes.windll.ole32
_oleaut32 = ctypes.windll.oleaut32

_COINIT_APARTMENTTHREADED = 0x2
_CLSCTX_INPROC_SERVER = 0x1
_TREESCOPE_DESCENDANTS = 4

_UIA_CONTROL_TYPE_PROP = 30003
_UIA_NAME_PROP = 30005
_UIA_AUTOMATION_ID_PROP = 30011

_UIA_BUTTON_TYPE = 50000
_UIA_LIST_ITEM_TYPE = 50007
_UIA_GROUP_TYPE = 50026
_UIA_RADIO_BUTTON_TYPE = 50013


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_uint8 * 8),
    ]


class _VARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", ctypes.c_ushort),
        ("wReserved1", ctypes.c_ushort),
        ("wReserved2", ctypes.c_ushort),
        ("wReserved3", ctypes.c_ushort),
        ("val", ctypes.c_uint64 * 2),
    ]


_CLSID_CUIAutomation = _GUID(
    0xFF48DBA4, 0x60EF, 0x4201,
    (ctypes.c_uint8 * 8)(0xAA, 0x87, 0x54, 0x10, 0x3E, 0xEF, 0x59, 0x4E),
)
_IID_IUIAutomation = _GUID(
    0x30CBE57D, 0xD9D0, 0x452A,
    (ctypes.c_uint8 * 8)(0xAB, 0x13, 0x7A, 0xC5, 0xAC, 0x48, 0x25, 0xEE),
)


def _call_com(obj, index, restype, *argtypes_and_args):
    vtbl = ctypes.cast(
        ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p)).contents,
        ctypes.POINTER(ctypes.c_void_p),
    )
    argtypes = [t for t, _ in argtypes_and_args]
    args = [v for _, v in argtypes_and_args]
    proto = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return proto(vtbl[index])(obj, *args)


def _release(obj):
    if obj and getattr(obj, "value", None):
        _call_com(obj, 2, ctypes.c_ulong)


def _prop_int(element, prop_id):
    var = _VARIANT()
    hr = _call_com(
        element, 10, ctypes.c_long,
        (ctypes.c_int, prop_id),
        (ctypes.POINTER(_VARIANT), ctypes.byref(var)),
    )
    value = int(var.val[0]) if hr == 0 and var.vt == 3 else 0
    _oleaut32.VariantClear(ctypes.byref(var))
    return value


def _prop_str(element, prop_id):
    var = _VARIANT()
    hr = _call_com(
        element, 10, ctypes.c_long,
        (ctypes.c_int, prop_id),
        (ctypes.POINTER(_VARIANT), ctypes.byref(var)),
    )
    text = ""
    if hr == 0 and var.vt == 8 and var.val[0]:
        text = ctypes.wstring_at(var.val[0])
    _oleaut32.VariantClear(ctypes.byref(var))
    return text


def _bounding_rect(element):
    rect = wt.RECT()
    hr = _call_com(
        element, 43, ctypes.c_long,
        (ctypes.POINTER(wt.RECT), ctypes.byref(rect)),
    )
    if hr != 0:
        return None
    if rect.right <= rect.left or rect.bottom <= rect.top:
        return None
    return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))


def _rect_center(rect):
    return ((rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2)


def find_paint_controls(hwnd):
    """Discover Paint's canvas, tools, and color swatches using UI Automation.

    Returns a dict with:
      - canvas_rect: (left, top, right, bottom) or None
      - pencil_pos: (x, y) or None
      - brush_pos: (x, y) or None
      - colors: dict[swatch_name, (x, y)]
    """
    info = {
        "canvas_rect": None,
        "pencil_pos": None,
        "brush_pos": None,
        "colors": {},
    }
    if not hwnd:
        return info

    hr_init = _ole32.CoInitializeEx(None, _COINIT_APARTMENTTHREADED)
    should_uninit = hr_init in (0, 1)

    uia = ctypes.c_void_p()
    root_el = ctypes.c_void_p()
    true_cond = ctypes.c_void_p()
    arr = ctypes.c_void_p()

    try:
        hr = _ole32.CoCreateInstance(
            ctypes.byref(_CLSID_CUIAutomation), None, _CLSCTX_INPROC_SERVER,
            ctypes.byref(_IID_IUIAutomation), ctypes.byref(uia),
        )
        if hr != 0 or not uia.value:
            return info

        if _call_com(
            uia, 6, ctypes.c_long,
            (wt.HWND, hwnd),
            (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(root_el)),
        ) != 0 or not root_el.value:
            return info

        if _call_com(
            uia, 21, ctypes.c_long,
            (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(true_cond)),
        ) != 0 or not true_cond.value:
            return info

        if _call_com(
            root_el, 6, ctypes.c_long,
            (ctypes.c_int, _TREESCOPE_DESCENDANTS),
            (ctypes.c_void_p, true_cond),
            (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(arr)),
        ) != 0 or not arr.value:
            return info

        count = ctypes.c_int()
        if _call_com(
            arr, 3, ctypes.c_long,
            (ctypes.POINTER(ctypes.c_int), ctypes.byref(count)),
        ) != 0:
            return info

        palette_names = {name.lower(): name for name, _ in PAINT_PALETTE}
        colors_group_rect = None
        list_items = []

        for idx in range(count.value):
            child = ctypes.c_void_p()
            if _call_com(
                arr, 4, ctypes.c_long,
                (ctypes.c_int, idx),
                (ctypes.POINTER(ctypes.c_void_p), ctypes.byref(child)),
            ) != 0 or not child.value:
                continue

            try:
                ctrl_type = _prop_int(child, _UIA_CONTROL_TYPE_PROP)
                aid = _prop_str(child, _UIA_AUTOMATION_ID_PROP)
                name = _prop_str(child, _UIA_NAME_PROP)
                rect = _bounding_rect(child)
                if rect is None:
                    continue

                if aid == "image":
                    info["canvas_rect"] = rect
                elif aid == "PencilTool" or (
                    ctrl_type == _UIA_BUTTON_TYPE and name.lower() == "pencil"
                ):
                    info["pencil_pos"] = _rect_center(rect)
                elif aid == "BrushesSplitButton" or (
                    ctrl_type in (_UIA_BUTTON_TYPE, _UIA_RADIO_BUTTON_TYPE)
                    and name.lower() == "brushes"
                ):
                    info["brush_pos"] = _rect_center(rect)
                elif ctrl_type == _UIA_GROUP_TYPE and name.lower() in (
                    "colors", "颜色",
                ):
                    colors_group_rect = rect
                elif ctrl_type == _UIA_LIST_ITEM_TYPE:
                    canonical = palette_names.get(name.lower())
                    if canonical:
                        info["colors"][canonical] = _rect_center(rect)
                    list_items.append((rect, name))
            finally:
                _release(child)

        # Fallback for localized Windows: match the 20 swatches by grid position
        # inside the Colors group if named lookup didn't find all 20.
        if len(info["colors"]) < len(PAINT_PALETTE) and colors_group_rect:
            gx0, gy0, gx1, gy1 = colors_group_rect
            swatches = [
                r for r, _ in list_items
                if r[0] >= gx0 and r[2] <= gx1 and r[1] >= gy0 and r[3] <= gy1
                and 20 <= (r[2] - r[0]) <= 60 and 20 <= (r[3] - r[1]) <= 60
            ]
            if len(swatches) == len(PAINT_PALETTE):
                # Sort top-to-bottom (2 rows), then left-to-right (10 cols)
                swatches.sort(key=lambda r: (round((r[1] + r[3]) / 2 / 20), r[0]))
                for (swatch_name, _), rect in zip(PAINT_PALETTE, swatches):
                    info["colors"].setdefault(swatch_name, _rect_center(rect))
    except Exception:
        pass
    finally:
        _release(arr)
        _release(true_cond)
        _release(root_el)
        _release(uia)
        if should_uninit:
            _ole32.CoUninitialize()

    return info
