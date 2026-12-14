"""Keeping the upscale worker out of owner's way (Charles, 2026-12-05: "i dont plan on capping the bot for now, can we
just have it defer to other programs using the gpu/cpu so it doesn't crash my computer when im using it or gaming").

The worker asks `Quiet.why_wait()` before it starts a job and every so often while a CPU job runs. Any of these means wait:

- a game is running: a process whose program sits in a game library folder (Steam, Epic, Riot, Battle.net, EA, Ubisoft,
  GOG, Xbox), or anything else filling the screen in front (a game in borderless mode, a full-screen video);
- the card is busy with something that isn't the experiments: its use, sampled over a few seconds, at or over
  GPU_BUSY_PCT while nobody holds the experiments' GPU lock (when they hold it, the use is theirs, and the lock protocol
  already deals with them);
- the switch file `quiet` in the upscale queue folder exists (owner's own off switch, `@bot quiet on`).

A new job waits until the machine has been calm for CALM_S, so tabbing out of a game for a minute doesn't start one. A
CPU job already running is suspended and picks up where it stopped once it's calm again. A job on the card is short
(seconds to a minute or so), so it finishes.

The worker runs in owner's own logged-in session (the task is "interactive only"), which is why it can see the window
in front.
"""

import json
import os
import subprocess
import time
from pathlib import Path

GPU_BUSY_PCT = 60.0       # the card's use, from something else, that counts as busy (an idle desktop read 36%)
GPU_SAMPLES = 3
CALM_S = 120.0            # how long it has to be calm before a job starts or a suspended one goes on
GAME_DIRS = ("\\steamapps\\common\\", "\\epic games\\", "\\riot games\\", "\\ea games\\",
             "\\ubisoft game launcher\\games\\", "\\gog galaxy\\games\\", "\\xboxgames\\", "\\program files\\modifiablewindowsapps\\")
# the launchers that sit in those folders and stay open in the tray: not a game (Charles, 2026-12-07: the Epic launcher
# held his 7:38 pm upscale)
LAUNCHER_DIRS = ("\\epic games\\launcher\\", "\\epic games\\epic online services\\", "\\epic online services\\",
                 "\\riot games\\riot client\\", "\\steamapps\\common\\steamworks shared\\",
                 "\\steamapps\\common\\steam controller configs\\")
NOT_FULL_SCREEN = {"explorer.exe", "lockapp.exe", "searchhost.exe", "shellexperiencehost.exe", "startmenuexperiencehost.exe",
                   "textinputhost.exe", "applicationframehost.exe"}
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def game_running(procs=None) -> str | None:
    """The name of a running program from a game library folder, or None."""
    if procs is None:
        try:
            import psutil
            procs = []
            for p in psutil.process_iter(["exe", "name"]):
                procs.append((p.info.get("exe") or "", p.info.get("name") or ""))
        except Exception:  # noqa: BLE001  (no psutil: can't tell)
            return None
    for exe, name in procs:
        low = (exe or "").lower()
        if any(d in low for d in GAME_DIRS) and not any(d in low for d in LAUNCHER_DIRS):
            return name or Path(exe).name
    return None


def full_screen_app() -> str | None:
    """The program whose window fills the screen in front, or None. Windows only."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        cls = ctypes.create_unicode_buffer(64)
        user32.GetClassNameW(hwnd, cls, 64)
        if cls.value in ("Progman", "WorkerW", "Shell_TrayWnd"):     # the desktop and the taskbar
            return None
        rect = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))

        class MONITORINFO(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                        ("dwFlags", wintypes.DWORD)]

        mi = MONITORINFO()
        mi.cbSize = ctypes.sizeof(MONITORINFO)
        user32.GetMonitorInfoW(user32.MonitorFromWindow(hwnd, 2), ctypes.byref(mi))
        m = mi.rcMonitor
        if not (rect.left <= m.left and rect.top <= m.top and rect.right >= m.right and rect.bottom >= m.bottom):
            return None
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        import psutil
        name = psutil.Process(pid.value).name()
        return None if name.lower() in NOT_FULL_SCREEN else name
    except Exception:  # noqa: BLE001  (can't read it: don't guess)
        return None


def gpu_use(samples: int = GPU_SAMPLES, gap: float = 1.0, sleep=time.sleep) -> float | None:
    """The card's use in percent, averaged over a few samples a second apart, or None without nvidia-smi."""
    vals = []
    for i in range(samples):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20, creationflags=NO_WINDOW)
            vals.append(float(out.stdout.split()[0]))
        except Exception:  # noqa: BLE001
            return None
        if i + 1 < samples:
            sleep(gap)
    return sum(vals) / len(vals) if vals else None


class Quiet:
    def __init__(self, queue_dir: Path, lock_held=lambda: False, game=game_running, front=full_screen_app,
                 gpu=gpu_use, clock=time.time, calm_s: float = CALM_S, log=print):
        self.dir = Path(queue_dir)
        self.lock_held, self.game, self.front, self.gpu = lock_held, game, front, gpu
        self.clock, self.calm_s, self.log = clock, calm_s, log
        self.busy_until = 0.0        # the last time it was busy, plus CALM_S
        self.last_why = ""

    @property
    def switch(self) -> Path:
        return self.dir / "quiet"

    @property
    def note_file(self) -> Path:
        return self.dir / "paused.json"

    def why_busy(self) -> str | None:
        """Why the machine is busy right now, or None."""
        if self.switch.exists():
            return "owner switched upscales off for now"
        g = self.game()
        if g:
            return f"{g} is running"
        f = self.front()
        if f:
            return f"{f} is full screen"
        if not self.lock_held():
            use = self.gpu()
            if use is not None and use >= GPU_BUSY_PCT:
                return f"the card is {use:.0f}% busy with something else"
        return None

    def why_wait(self) -> str | None:
        """Why a job shouldn't run now: busy now, or busy less than CALM_S ago. Keeps paused.json up to date, which the
        bot reads to tell people their upscale waits."""
        why = self.why_busy()
        now = self.clock()
        if why:
            self.busy_until = now + self.calm_s
            self.last_why = why
        elif now < self.busy_until:
            why = f"waiting for {int(self.busy_until - now)} s of calm ({self.last_why} just now)"
        if why:
            try:
                self.note_file.write_text(json.dumps({"why": why, "at": now}), encoding="utf-8")
            except OSError:
                pass
        else:
            self.note_file.unlink(missing_ok=True)
        return why


def paused_note(queue_dir: Path, now: float | None = None, fresh_s: float = 180.0) -> str | None:
    """What the worker last said it's waiting for, when it said it recently (the bot's ETA uses it)."""
    try:
        d = json.loads((Path(queue_dir) / "paused.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    now = time.time() if now is None else now
    return str(d.get("why") or "") if now - float(d.get("at") or 0) <= fresh_s else None
