"""Keep the pipeline offline and on our own model files.

Call lock_down() first thing, before torch, timm, pyiqa, facexlib or
insightface are imported. It does four things:

1. Environment. Hugging Face offline switches on, every HTTP proxy set to a
   dead local port (127.0.0.1:9) so a stray web request fails loudly, and the
   cache folders (TORCH_HOME, HF_HOME and the rest) moved under
   models\\cache so nothing new lands in the user folder.
2. A socket guard. Any connection to a host that isn't this PC is written to
   network_attempts() and refused with NetworkBlocked. Libraries sometimes
   swallow errors, so the record is what tells us something tried.
3. Safe loading. torch.load always runs with weights_only=True, even when a
   library asks for False (pyiqa does). torch.jit.load always refuses,
   because the TorchScript files wait for Charles's yes. Both are patched on
   the torch module, so they also cover libraries that call them.
4. Download stubs. torch.hub downloads refuse. patch_facexlib(),
   patch_pyiqa() and patch_timm() point those libraries at our files in
   models\\ instead of their download code. Call them after lock_down(),
   before creating any of their models.

snapshot_caches() and new_cache_files() list the user-folder caches before
and after a run, so the sidecar can show any file that appeared anyway.
"""

import os
import socket
import sys
from pathlib import Path
from urllib.parse import urlparse

from . import paths

DEAD_PROXY = "http://127.0.0.1:9"
LOOPBACK_NAMES = {"localhost", "127.0.0.1", "::1", "0.0.0.0", ""}

_attempts: list[dict] = []   # every blocked or suspicious network attempt
_load_notes: list[str] = []  # torch.load calls where we overrode the caller
_locked = False


class NetworkBlocked(ConnectionError):
    """Something tried to reach a host that isn't this PC."""


class BlockedLoad(Exception):
    """A loader we don't allow (TorchScript, or a download stub).

    Deliberately not a RuntimeError: pyiqa's CLIP loader catches RuntimeError
    around torch.jit.load and then falls back to other loading code.
    """


def network_attempts() -> list[dict]:
    return list(_attempts)


def load_notes() -> list[str]:
    return list(_load_notes)


def _record(kind: str, target: str, where: str = "") -> None:
    _attempts.append({"kind": kind, "target": target, "where": where})


# -- 1. environment ---------------------------------------------------------

def _set_environment() -> dict:
    cache = paths.CACHE
    env = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
        "ORT_DISABLE_TELEMETRY": "1",
        "HTTP_PROXY": DEAD_PROXY,
        "HTTPS_PROXY": DEAD_PROXY,
        "ALL_PROXY": DEAD_PROXY,
        "http_proxy": DEAD_PROXY,
        "https_proxy": DEAD_PROXY,
        "all_proxy": DEAD_PROXY,
        "NO_PROXY": "localhost,127.0.0.1",
        "no_proxy": "localhost,127.0.0.1",
        # Caches. torch.hub (and so pyiqa's and facexlib's default folders)
        # follows TORCH_HOME. Hugging Face and timm follow HF_HOME.
        "TORCH_HOME": str(cache / "torch"),
        "HF_HOME": str(cache / "huggingface"),
        "HF_HUB_CACHE": str(cache / "huggingface" / "hub"),
        "XDG_CACHE_HOME": str(cache),
        "MPLCONFIGDIR": str(cache / "matplotlib"),
        "NUMBA_CACHE_DIR": str(cache / "numba"),
        "INSIGHTFACE_HOME": str(cache / "insightface"),
    }
    os.environ.update(env)
    return env


# -- 2. socket guard --------------------------------------------------------

def _is_loopback(host) -> bool:
    if host is None:
        return True
    host = str(host).strip("[]").lower()
    return host in LOOPBACK_NAMES or host.startswith("127.")


def _caller() -> str:
    """The first frame outside this file and the socket module, for the record."""
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_code.co_filename
        if not name.endswith(("offline.py", "socket.py")):
            return f"{name}:{frame.f_lineno}"
        frame = frame.f_back
    return ""


def _install_socket_guard() -> None:
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def getaddrinfo(host, *args, **kwargs):
        if not _is_loopback(host if not isinstance(host, bytes) else host.decode()):
            _record("dns lookup", str(host), _caller())
            raise NetworkBlocked(f"blocked a lookup of {host!r}: the pipeline runs offline")
        return real_getaddrinfo(host, *args, **kwargs)

    def check(address) -> None:
        if isinstance(address, tuple) and address:
            host, port = address[0], address[1] if len(address) > 1 else None
            if not _is_loopback(host):
                _record("connect", f"{host}:{port}", _caller())
                raise NetworkBlocked(f"blocked a connection to {host}:{port}: the pipeline runs offline")
            if port == 9:
                # The dead proxy. Something tried to go online through it.
                _record("connect via dead proxy", f"{host}:{port}", _caller())

    def connect(self, address):
        check(address)
        return real_connect(self, address)

    def connect_ex(self, address):
        check(address)
        return real_connect_ex(self, address)

    socket.getaddrinfo = getaddrinfo
    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex


# -- 3. safe loading ----------------------------------------------------------

def _patch_torch() -> None:
    import torch
    import torch.hub
    import torch.jit
    import torch.serialization

    real_load = torch.serialization.load

    def safe_load(f, map_location=None, pickle_module=None, *, weights_only=None, mmap=None, **kwargs):
        if pickle_module is not None:
            raise BlockedLoad(f"torch.load with a custom pickle module was refused ({f})")
        if weights_only is not True:
            _load_notes.append(f"torch.load({f}) asked for weights_only={weights_only}; ran with True "
                               f"(called from {_caller()})")
        return real_load(f, map_location=map_location, weights_only=True, mmap=mmap, **kwargs)

    def refuse_jit(f, *args, **kwargs):
        raise BlockedLoad(f"torch.jit.load({f}) refused: TorchScript files wait for Charles's yes")

    def refuse_download(url, *args, **kwargs):
        _record("torch.hub download", str(url), _caller())
        raise BlockedLoad(f"torch.hub tried to download {url}: point the loader at our local file instead")

    def refuse_hub_load(*args, **kwargs):
        _record("torch.hub.load", repr(args[:2]), _caller())
        raise BlockedLoad("torch.hub.load refused: it fetches code and model files")

    torch.load = safe_load
    torch.serialization.load = safe_load
    torch.jit.load = refuse_jit
    torch.jit._serialization.load = refuse_jit
    torch.hub.download_url_to_file = refuse_download
    torch.hub.load_state_dict_from_url = refuse_download
    torch.hub.load = refuse_hub_load


def lock_down() -> dict:
    """Run once, before torch and the model libraries are imported. Returns the env it set."""
    global _locked
    if _locked:
        return {}
    for name in ("torch", "timm", "pyiqa", "facexlib", "insightface", "huggingface_hub"):
        if name in sys.modules:
            raise RuntimeError(f"offline.lock_down() must run before {name} is imported")
    env = _set_environment()
    for folder in ("torch", "huggingface", "matplotlib", "numba", "insightface"):
        (paths.CACHE / folder).mkdir(parents=True, exist_ok=True)
    _install_socket_guard()
    _patch_torch()
    _locked = True
    return env


# -- 4. point libraries at our files -------------------------------------------

def patch_facexlib() -> None:
    """facexlib's init_* functions download into the package folder and load
    without the safe flag. Swap them for our loaders, which read models\\."""
    import facexlib.detection
    import facexlib.parsing
    import facexlib.utils.face_restoration_helper as frh

    from . import loaders

    def init_detection_model(model_name, half=False, device="cuda", model_rootpath=None):
        if model_name != "retinaface_resnet50":
            raise BlockedLoad(f"facexlib detector {model_name} isn't on disk (only retinaface_resnet50 is)")
        return loaders.load_retinaface(device)

    def init_parsing_model(model_name="bisenet", half=False, device="cuda", model_rootpath=None):
        if model_name != "parsenet":
            raise BlockedLoad(f"facexlib parser {model_name} isn't on disk (only parsenet is)")
        return loaders.load_parsenet(device)

    for module in (facexlib.detection, frh):
        module.init_detection_model = init_detection_model
    for module in (facexlib.parsing, frh):
        module.init_parsing_model = init_parsing_model


def patch_timm() -> None:
    """timm downloads ImageNet checkpoints from Hugging Face when pretrained=True.
    Give it our local file instead, by model name. Unknown names refuse."""
    import timm

    real_create = getattr(timm.create_model, "_real", timm.create_model)

    def create_model(model_name, pretrained=False, **kwargs):
        if pretrained:
            base = str(model_name).split(".")[0]
            local = paths.TIMM_FILES.get(base)
            if local is None or not Path(local).is_file():
                _record("timm checkpoint", str(model_name), _caller())
                raise BlockedLoad(f"timm wanted pretrained {model_name}, which isn't in models\\eval")
            overlay = dict(kwargs.pop("pretrained_cfg_overlay", None) or {})
            overlay["file"] = str(local)
            overlay["source"] = ""  # so timm takes the file, not the hub
            kwargs["pretrained_cfg_overlay"] = overlay
        return real_create(model_name, pretrained=pretrained, **kwargs)

    create_model._real = real_create
    timm.create_model = create_model
    import timm.models
    timm.models.create_model = create_model


def patch_pyiqa() -> None:
    """pyiqa asks for every checkpoint by URL. Map the file name at the end of
    the URL to our copy under models\\eval, or refuse."""
    patch_timm()
    patch_facexlib()
    import pyiqa  # noqa: F401  (loads pyiqa.utils.download_util and pyiqa.archs.arch_util)
    import pyiqa.archs.arch_util
    import pyiqa.utils.download_util

    original = pyiqa.utils.download_util.load_file_from_url
    if getattr(original, "_ours", False):
        return

    def load_file_from_url(url, model_dir=None, progress=True, file_name=None):
        name = file_name or os.path.basename(urlparse(url).path)
        local = paths.PYIQA_FILES.get(name)
        if local is None or not Path(local).is_file():
            _record("pyiqa download", str(url), _caller())
            raise BlockedLoad(f"pyiqa wanted {url}, and {name} isn't in models\\eval")
        return str(local)

    load_file_from_url._ours = True
    # Modules that did "from ... import load_file_from_url" hold their own
    # reference, so replace it wherever it's already been copied.
    for module in list(sys.modules.values()):
        if module is not None and module.__name__.startswith("pyiqa") \
                and getattr(module, "load_file_from_url", None) is original:
            module.load_file_from_url = load_file_from_url


# -- cache snapshots ----------------------------------------------------------

def cache_folders() -> list[Path]:
    """User-folder caches that libraries write to when they aren't redirected."""
    home = Path(os.environ.get("USERPROFILE") or Path.home())
    import importlib.util
    folders = [home / ".cache", home / ".insightface"]
    spec = importlib.util.find_spec("facexlib")
    if spec and spec.origin:
        folders.append(Path(spec.origin).parent / "weights")
    folders.append(paths.CACHE)
    return folders


def snapshot_caches() -> dict[str, dict[str, list]]:
    """{folder: {file: [size, mtime]}} for every file under cache_folders()."""
    snap = {}
    for folder in cache_folders():
        files = {}
        if folder.is_dir():
            for root, _, names in os.walk(folder):
                for name in names:
                    p = os.path.join(root, name)
                    try:
                        st = os.stat(p)
                    except OSError:
                        continue
                    files[p] = [st.st_size, round(st.st_mtime, 3)]
        snap[str(folder)] = files
    return snap


def new_cache_files(before: dict, after: dict) -> dict[str, list[str]]:
    """Files that are new or changed in after, by folder."""
    out = {}
    for folder, files in after.items():
        old = before.get(folder, {})
        changed = sorted(p for p, meta in files.items() if old.get(p) != meta)
        out[folder] = changed
    return out
