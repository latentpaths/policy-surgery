"""Fixed-seed diagnostic video rendering and shared multi-panel ffmpeg encoder."""

import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import acceptance
from .io import DEPLOYMENT_DIR, WEIGHTS_CACHE, read_json, read_protocol, write_json
from .policy import Policy
from .world import CONDITIONS, episode


def panel_frame(episodes, labels, index):
    canvas = Image.new("RGB", (600 * len(labels), 464), "black")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=32)
    for i, (ep, label) in enumerate(zip(episodes, labels, strict=True)):
        x = i * 600
        draw.text((x + 300, 38), label, font=font, fill="#f2eddf", anchor="mm")
        frames = ep["frames"]
        image = Image.fromarray(frames[min(index, len(frames) - 1)])
        canvas.paste(image.resize((600, 400)), (x, 64))
        if i:
            draw.line((x, 0, x, 464), fill="#474740", width=2)
    return canvas


def encode_panel_video(
    clips,
    labels,
    video_path: Path,
    *,
    poster_path: Path | None = None,
    poster_selector=None,
    hold_frames: int = 50,
    crf: int | None = None,
    overwrite: bool = False,
):
    """Encode one or more side-by-side episode clips into an H.264 MP4."""
    width, height = 600 * len(labels), 464
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        *(["-y"] if overwrite else []),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        "25",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        *(["-crf", str(crf)] if crf is not None else []),
        "-movflags",
        "+faststart",
        str(video_path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        for clip_index, episodes in enumerate(clips):
            count = max(len(e["frames"]) for e in episodes)
            last_frame = None
            for i in range(count):
                frame = panel_frame(episodes, labels, i)
                last_frame = frame
                if (
                    poster_path is not None
                    and poster_selector is not None
                    and poster_selector(clip_index, i, count)
                ):
                    frame.save(poster_path)
                process.stdin.write(frame.tobytes())
            if last_frame is not None:
                if poster_path is not None and poster_selector is None and clip_index == 0:
                    last_frame.save(poster_path)
                if hold_frames:
                    process.stdin.write(last_frame.tobytes() * hold_frames)
        process.stdin.close()
        error = process.stderr.read().decode()
        if process.wait():
            raise RuntimeError(error[:300] or "ffmpeg failed")


def render(root, gate, condition, destination=None):
    protocol = read_protocol(root)
    gp = acceptance.protocol(gate)
    approvals = read_json(gate / "approval.json")["runs"]
    base = acceptance.base_policy(gp)
    policies, details = [base], [{"label": "Original controller", "status": "No patch"}]
    for goal in ("reward", "completion"):
        search = root / "search" / f"{condition}-llm-{goal}-seed0"
        candidates = read_json(search / "candidates.json")
        valid = [c for c in candidates if "development" in c]
        baseline = read_json(root / "development-baseline.json")

        def rank(c, goal=goal, baseline=baseline):
            if goal == "reward":
                return (c["development"]["mean_return"],)
            return (
                c["nominal"]["goal_success_rate"]
                >= baseline["nominal"]["goal_success_rate"] - 0.05 - 1e-12,
                c["development"]["goal_success_rate"],
                c["nominal"]["goal_success_rate"],
                c["development"]["mean_return"],
                -c["id"],
            )

        chosen = max(valid, key=rank) if valid else None
        approval = next(r for r in approvals if r["run"] == search.name)
        accepted = bool(
            chosen
            and approval["accepted"]
            and approval["candidate"]["actor_sha256"] == chosen["actor_sha256"]
        )
        policies.append(
            Policy.load(search / "candidates" / f"{chosen['id']:02d}.npz") if chosen else base
        )
        details.append(
            {
                "label": f"{goal.title()}-guided proposal",
                "run": search.name,
                "candidate": chosen["id"] if chosen else None,
                "status": "APPROVED"
                if accepted
                else "UNAPPROVED / diagnostic only"
                if chosen
                else "No valid proposal; original",
                "rule": "Search seed 0; best development score under its generation objective",
            }
        )
    seed = gp["test_seeds"][0]
    episodes = [episode(model, CONDITIONS[condition], seed, render=True) for model in policies]
    output = (Path(destination) if destination else root / "videos") / condition
    if output.exists():
        raise FileExistsError("Video exists; preserve it")
    output.mkdir(parents=True)
    encode_panel_video(
        [episodes],
        ["Original", "Return", "Success"],
        output / "replay.mp4",
        poster_path=output / "poster.png",
        hold_frames=50,
    )
    write_json(
        output / "replay.json",
        {
            "source_protocol_sha256": protocol["protocol_sha256"],
            "test_seed": seed,
            "condition": condition,
            "details": details,
            "actor_hashes": [p.digest() for p in policies],
            "episodes": [{k: v for k, v in e.items() if k != "frames"} for e in episodes],
        },
    )
    return str(output / "replay.mp4")


def render_reversal(destination):
    base = Policy.load(WEIGHTS_CACHE / "base.npz")
    policy = Policy.load(
        DEPLOYMENT_DIR / "control-v2/search/mirrored_thrusters-llm-seed0/frozen.npz"
    )
    models = [base, policy]
    episodes = [episode(m, CONDITIONS["mirrored_thrusters"], 1000, render=True) for m in models]
    out = Path(destination) / "reversal"
    out.mkdir(parents=True, exist_ok=False)
    encode_panel_video(
        [episodes],
        ["Original", "Edited"],
        out / "reversal-llm.mp4",
        poster_path=out / "reversal-llm.png",
        hold_frames=50,
    )
    write_json(
        out / "reversal-llm.json",
        {
            "seed": 1000,
            "condition": "mirrored_thrusters",
            "actor_hashes": [m.digest() for m in models],
            "episodes": [{k: v for k, v in e.items() if k != "frames"} for e in episodes],
        },
    )
    return str(out / "reversal-llm.mp4")
