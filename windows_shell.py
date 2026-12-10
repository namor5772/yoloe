"""The two things this app asks of the Windows shell, done through COM with ctypes.

* `identify_window` makes a window count as an app of its own on the taskbar.
* `create_shortcut` writes a .lnk file (used by tools/create_shortcut.py).

Why the first is needed. The app runs inside pythonw.exe, and Windows decides
which taskbar button a window belongs to, and that button's icon and name, from
the program file. Left alone, the window is filed under "Python", or under IDLE's
button if IDLE is open. The usual advice is to declare an identity for the whole
process (SetCurrentProcessExplicitAppUserModelID). On Windows 11 that separates
the button but it still shows Python's name and icon. What does work is to
describe the app on the window itself, which is how web browsers give installed
web apps their own taskbar buttons.
"""

from __future__ import annotations

import ctypes
import uuid
from ctypes import wintypes
from pathlib import Path


def _guid(text: str):
    """A GUID in the 16-byte layout Windows expects."""
    return (ctypes.c_ubyte * 16).from_buffer_copy(uuid.UUID(text).bytes_le)


CLSID_SHELL_LINK = _guid("00021401-0000-0000-C000-000000000046")
IID_SHELL_LINK = _guid("000214F9-0000-0000-C000-000000000046")
IID_PERSIST_FILE = _guid("0000010B-0000-0000-C000-000000000046")
IID_PROPERTY_STORE = _guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99")

# The System.AppUserModel.* properties: one shared GUID plus a number each.
APP_USER_MODEL = "9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"
RELAUNCH_COMMAND, RELAUNCH_ICON, RELAUNCH_NAME, APP_ID = 2, 3, 4, 5


class _PropertyKey(ctypes.Structure):
    _fields_ = [("group", ctypes.c_ubyte * 16), ("number", wintypes.DWORD)]


class _TextValue(ctypes.Structure):
    """A PROPVARIANT that holds a string: a type tag, padding, then the pointer."""

    _fields_ = [
        ("type", ctypes.c_ushort),
        ("reserved", ctypes.c_ushort * 3),
        ("text", ctypes.c_wchar_p),
        ("unused", ctypes.c_void_p),
    ]


def _method(com_object: ctypes.c_void_p, index: int, *argument_types):
    """Return method number `index` of a COM object as a Python function.

    A COM object begins with a pointer to a table of its functions. Each takes
    the object itself as its first argument and returns an HRESULT, which ctypes
    turns into an OSError when it reports failure.
    """
    table = ctypes.cast(com_object, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    function = ctypes.WINFUNCTYPE(ctypes.HRESULT, ctypes.c_void_p, *argument_types)(table[index])
    return lambda *arguments: function(com_object, *arguments)


def _release(com_object: ctypes.c_void_p) -> None:
    _method(com_object, 2)()  # IUnknown::Release


def _interface(com_object: ctypes.c_void_p, interface_id) -> ctypes.c_void_p:
    """Ask a COM object for another of its interfaces (IUnknown::QueryInterface)."""
    result = ctypes.c_void_p()
    _method(com_object, 0, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(
        ctypes.byref(interface_id), ctypes.byref(result)
    )
    return result


def _set_text(store: ctypes.c_void_p, number: int, text: str) -> None:
    """Set one System.AppUserModel property on an IPropertyStore and commit it."""
    key = _PropertyKey(_guid(APP_USER_MODEL), number)
    value = _TextValue(type=31, text=text)  # 31 = VT_LPWSTR, a wide string
    _method(store, 6, ctypes.POINTER(_PropertyKey), ctypes.POINTER(_TextValue))(  # SetValue
        ctypes.byref(key), ctypes.byref(value)
    )
    _method(store, 7)()  # Commit


def identify_window(window: int, app_id: str, name: str, icon: Path, command: str) -> None:
    """Give the top-level window `window` (an HWND) its own taskbar button, name and icon.

    `command` is what Windows runs if the user pins the button and clicks it later.
    Raises OSError if Windows refuses.
    """
    shell32 = ctypes.windll.shell32
    shell32.SHGetPropertyStoreForWindow.argtypes = (wintypes.HWND, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
    shell32.SHGetPropertyStoreForWindow.restype = ctypes.HRESULT
    store = ctypes.c_void_p()
    shell32.SHGetPropertyStoreForWindow(window, ctypes.byref(IID_PROPERTY_STORE), ctypes.byref(store))
    try:
        _set_text(store, APP_ID, app_id)
        _set_text(store, RELAUNCH_ICON, f"{icon},0")
        _set_text(store, RELAUNCH_COMMAND, command)
        _set_text(store, RELAUNCH_NAME, name)
    finally:
        _release(store)


def desktop_folder() -> Path:
    """The user's real Desktop folder. OneDrive often moves it out of the user folder."""
    shell32 = ctypes.windll.shell32
    shell32.SHGetFolderPathW.argtypes = (wintypes.HWND, ctypes.c_int, wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR)
    shell32.SHGetFolderPathW.restype = ctypes.HRESULT
    path = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
    shell32.SHGetFolderPathW(None, 0x0010, None, 0, path)  # 0x0010 = CSIDL_DESKTOPDIRECTORY
    return Path(path.value)


def create_shortcut(
    link: Path, target: Path, arguments: str, folder: Path, icon: Path, description: str, app_id: str
) -> None:
    """Write (or overwrite) the shortcut file `link`.

    `app_id` should match the one the app gives `identify_window`: a pinned copy of
    the shortcut then lights up when the app runs, instead of a second button appearing.
    Raises OSError if Windows refuses.
    """
    ole32 = ctypes.windll.ole32
    ole32.CoInitialize(None)
    ole32.CoCreateInstance.argtypes = (
        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    )  # fmt: skip
    ole32.CoCreateInstance.restype = ctypes.HRESULT
    shortcut = ctypes.c_void_p()
    ole32.CoCreateInstance(
        ctypes.byref(CLSID_SHELL_LINK), None, 1, ctypes.byref(IID_SHELL_LINK), ctypes.byref(shortcut)
    )
    text = wintypes.LPCWSTR
    try:
        # The numbers are the methods' positions in the IShellLinkW interface.
        _method(shortcut, 20, text)(str(target))  # SetPath
        _method(shortcut, 11, text)(arguments)  # SetArguments
        _method(shortcut, 9, text)(str(folder))  # SetWorkingDirectory
        _method(shortcut, 17, text, ctypes.c_int)(str(icon), 0)  # SetIconLocation
        _method(shortcut, 7, text)(description)  # SetDescription

        store = _interface(shortcut, IID_PROPERTY_STORE)
        try:
            _set_text(store, APP_ID, app_id)
        finally:
            _release(store)

        file = _interface(shortcut, IID_PERSIST_FILE)
        try:
            _method(file, 6, text, wintypes.BOOL)(str(link), True)  # IPersistFile::Save
        finally:
            _release(file)
    finally:
        _release(shortcut)
