"""Writing panels, GIFs and MP4s, and the few text overlays the composites need.

MP4 encoding needs an ``ffmpeg`` binary. A compute node may not have one on ``PATH``, so the
``imageio-ffmpeg`` wheel (which ships its own static binary, no root needed) is tried next.
When neither exists the GIF is still written and the MP4 is skipped with a message -- a
missing encoder never costs the rest of a render job.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np

__all__ = [
    "find_ffmpeg", "hstack", "label_above", "pad_to", "resize_to_width", "save_png", "vstack",
    "write_gif",
    "write_mp4",
]

PAGE_RGB = (255, 255, 255)
INK_RGB = (26, 26, 26)


def save_png(img: np.ndarray, path: Path) -> Path:
    """Write an ``(H, W, 3)`` uint8 array as PNG, creating parent directories."""
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(img)).save(path)
    return path


def _font(size: int):
    from PIL import ImageFont

    try:
        import matplotlib

        ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        return ImageFont.truetype(str(ttf), size)
    except Exception:  # pragma: no cover - font lookup is best effort
        return ImageFont.load_default()


def label_above(img: np.ndarray, text: str, height: int = 34, size: int = 20) -> np.ndarray:
    """Add a white strip with centred text above an image (for composites only)."""
    from PIL import Image, ImageDraw

    h, w = img.shape[:2]
    canvas = Image.new("RGB", (w, h + height), PAGE_RGB)
    canvas.paste(Image.fromarray(img), (0, height))
    d = ImageDraw.Draw(canvas)
    font = _font(size)
    tw = d.textlength(text, font=font)
    d.text(((w - tw) / 2, (height - size) / 2 - 1), text, fill=INK_RGB, font=font)
    return np.asarray(canvas)


def pad_to(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """Pad with the page colour to exactly ``(h, w)``, image centred."""
    out = np.full((h, w, 3), PAGE_RGB, dtype=np.uint8)
    ih, iw = img.shape[:2]
    top, left = (h - ih) // 2, (w - iw) // 2
    out[top:top + ih, left:left + iw] = img[:h, :w]
    return out


def hstack(imgs: Sequence[np.ndarray], gap: int = 8) -> np.ndarray:
    """Side by side, equal heights by padding, separated by a page-coloured gap."""
    h = max(i.shape[0] for i in imgs)
    parts: List[np.ndarray] = []
    for k, im in enumerate(imgs):
        if k:
            parts.append(np.full((h, gap, 3), PAGE_RGB, dtype=np.uint8))
        parts.append(pad_to(im, h, im.shape[1]))
    return np.concatenate(parts, axis=1)


def vstack(imgs: Sequence[np.ndarray], gap: int = 8) -> np.ndarray:
    """Top to bottom, equal widths by padding."""
    w = max(i.shape[1] for i in imgs)
    parts: List[np.ndarray] = []
    for k, im in enumerate(imgs):
        if k:
            parts.append(np.full((gap, w, 3), PAGE_RGB, dtype=np.uint8))
        parts.append(pad_to(im, im.shape[0], w))
    return np.concatenate(parts, axis=0)


def _even(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return pad_to(img, h + h % 2, w + w % 2) if (h % 2 or w % 2) else img


def write_gif(frames: Sequence[np.ndarray], path: Path, fps: float,
              max_width: Optional[int] = None) -> Path:
    """Looping GIF via Pillow. ``max_width`` shrinks large composites to keep the file small."""
    from PIL import Image

    if not frames:
        raise ValueError("write_gif: no frames")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ims = [Image.fromarray(f) for f in frames]
    if max_width and ims[0].width > max_width:
        h = int(round(ims[0].height * max_width / ims[0].width))
        ims = [im.resize((max_width, h), Image.LANCZOS) for im in ims]
    ims[0].save(path, save_all=True, append_images=ims[1:],
                duration=int(round(1000.0 / max(fps, 0.1))), loop=0)
    return path


def find_ffmpeg() -> Optional[str]:
    """An ffmpeg binary: ``PATH`` first, then the one bundled with ``imageio-ffmpeg``."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def write_mp4(frames: Iterable[np.ndarray], path: Path, fps: float, crf: int = 18) -> bool:
    """H.264 MP4 from raw RGB frames; returns False (and says why) if it could not encode."""
    frames = [_even(f) for f in frames]
    if not frames:
        return False
    exe = find_ffmpeg()
    if exe is None:
        print("[media] no ffmpeg (PATH or imageio-ffmpeg); skipped " + str(path), file=sys.stderr)
        return False
    h, w = frames[0].shape[:2]
    if any(f.shape[:2] != (h, w) for f in frames):
        raise ValueError("write_mp4: frames differ in size")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", str(crf), "-movflags", "+faststart", str(path)]
    try:
        proc = subprocess.run(cmd, input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames),
                              capture_output=True, timeout=900)
    except subprocess.TimeoutExpired:
        print(f"[media] ffmpeg timed out on {path}", file=sys.stderr)
        return False
    if proc.returncode != 0:
        print(f"[media] ffmpeg failed on {path}: {proc.stderr.decode('utf-8', 'replace')[:300]}",
              file=sys.stderr)
        return False
    return True


def resize_to_width(img: np.ndarray, width: int) -> np.ndarray:
    """Proportional resize (Lanczos) to a given width; no-op if already that width."""
    from PIL import Image

    h, w = img.shape[:2]
    if w == width:
        return img
    return np.asarray(Image.fromarray(img).resize((width, max(1, round(h * width / w))),
                                                  Image.LANCZOS))
