"""Tests for the virtual file system."""

import os
import tempfile

from engine.resources.vfs import VFS, VFSError


def _make_dir(files):
    d = tempfile.mkdtemp()
    for rel, content in files.items():
        p = os.path.join(d, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(content)
    return d


def test_mount_and_read():
    d = _make_dir({"textures/foo.png": b"PNGDATA"})
    vfs = VFS()
    vfs.mount_directory("assets", d)
    assert vfs.exists("assets/textures/foo.png") is True
    assert vfs.read_bytes("assets/textures/foo.png") == b"PNGDATA"
    assert vfs.exists("assets/missing.png") is False


def test_mount_priority_newest_wins():
    d1 = _make_dir({"shared.txt": b"ONE"})
    d2 = _make_dir({"shared.txt": b"TWO"})
    vfs = VFS()
    vfs.mount_directory("assets", d1)
    vfs.mount_directory("assets", d2)
    assert vfs.read_bytes("assets/shared.txt") == b"TWO"


def test_mount_invalid_path():
    vfs = VFS()
    try:
        vfs.mount_directory("assets", "/nonexistent/path/xyz")
        assert False, "expected VFSError"
    except VFSError:
        pass


def test_unmount():
    d = _make_dir({"a.txt": b"x"})
    vfs = VFS()
    vfs.mount_directory("assets", d)
    assert vfs.unmount_directory("assets") is True
    assert vfs.exists("assets/a.txt") is False
    assert vfs.unmount_directory("assets") is False


def test_path_escape_rejected():
    d = _make_dir({"secret.txt": b"s"})
    vfs = VFS()
    vfs.mount_directory("assets", d)
    try:
        vfs.read_bytes("assets/../secret.txt")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_list_files():
    d = _make_dir({"a/x.txt": b"x", "a/b/y.txt": b"y", "c/z.txt": b"z"})
    vfs = VFS()
    vfs.mount_directory("assets", d)
    files = vfs.list_files("assets/a")
    assert "assets/a/x.txt" in files
    assert "assets/a/b/y.txt" in files


def test_close_clears_mounts():
    d = _make_dir({"a.txt": b"x"})
    vfs = VFS()
    vfs.mount_directory("assets", d)
    vfs.close()
    assert vfs.exists("assets/a.txt") is False
