"""FFmpeg video factory. Assembles footage, images and title cards; it does not generate AI video
unless you plug in a provider command (video/providers.json)."""
import argparse, json, shutil, subprocess, sys, textwrap
from pathlib import Path
from .common import ROOT, ConfigError, StageError, load_config, write_json

SIZES = {"9:16": (1080, 1920), "16:9": (1920, 1080), "1:1": (1080, 1080)}
IMAGES, VIDEOS = {".png", ".jpg", ".jpeg", ".webp"}, {".mp4", ".mov", ".mkv", ".webm"}
FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf",
         "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]


def validate(board, base):
    if board.get("format") not in SIZES:
        raise ConfigError(f"format must be one of {list(SIZES)}")
    scenes = board.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise ConfigError("storyboard needs a non-empty 'scenes' list")
    for i, s in enumerate(scenes):
        if not isinstance(s.get("duration"), (int, float)) or not 0.5 <= s["duration"] <= 60:
            raise ConfigError(f"scene {i + 1}: duration must be 0.5-60 seconds")
        for key in ("source", "voice_file"):
            if s.get(key) and not (base / s[key]).is_file():
                raise ConfigError(f"scene {i + 1}: {key} not found: {s[key]}")
        if s.get("source") and Path(s["source"]).suffix.lower() not in IMAGES | VIDEOS:
            raise ConfigError(f"scene {i + 1}: unsupported source type")
        color = str(s.get("color", "#101820"))
        if not (len(color) == 7 and color[0] == "#" and all(c in "0123456789abcdefABCDEF" for c in color[1:])):
            raise ConfigError(f"scene {i + 1}: color must be #RRGGBB")
    if board.get("music") and not (base / board["music"]).is_file():
        raise ConfigError(f"music not found: {board['music']}")


def ffmpeg(args, cwd):
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], cwd=cwd,
                       capture_output=True, text=True)
    if r.returncode:
        raise StageError("ffmpeg failed: " + r.stderr[-1500:])


def run_provider(kind, prompt, out):
    """Run the configured external generator. Returns False if none is usable."""
    f = ROOT / "video" / "providers.json"
    p = json.loads(f.read_text(encoding="utf-8")).get(kind, {}) if f.is_file() else {}
    if not p.get("enabled"):
        return False
    cmd = [c.replace("{prompt}", prompt).replace("{out}", str(out)) for c in p["command"]]
    try:
        subprocess.run(cmd, check=True, timeout=p.get("timeout_s", 900))
    except (OSError, subprocess.SubprocessError) as e:
        print(f"warning: {kind} provider failed ({type(e).__name__}); using local fallback", file=sys.stderr)
        return False
    return out.is_file()


def _stamp(t):
    ms = round(t * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def render(board, base, out_dir):
    base, out_dir = Path(base), Path(out_dir).resolve()
    validate(board, base)
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise StageError("ffmpeg/ffprobe not found on PATH")
    work = out_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    font = next((f for f in [board.get("font"), *FONTS] if f and Path(f).is_file()), None)
    if not font:
        raise ConfigError("no font found; set 'font' in the storyboard to a .ttf file")
    shutil.copy(font, work / "font.ttf")  # relative paths avoid FFmpeg's Windows escaping rules
    (w, h), fps = SIZES[board["format"]], board.get("fps", 30)
    segments, srt, kinds, t = [], [], set(), 0.0
    for i, s in enumerate(board["scenes"]):
        dur = s["duration"]
        src = (base / s["source"]).resolve() if s.get("source") else None
        voice = (base / s["voice_file"]).resolve() if s.get("voice_file") else None
        gen = s.get("generate")
        if not src and gen:
            target = work / f"gen{i}{'.mp4' if gen['type'] == 'video' else '.png'}"
            if run_provider(gen["type"], gen["prompt"], target):
                src = target
                kinds.add("generated")
        if not voice and s.get("voiceover") and run_provider("voice", s["voiceover"], work / f"voice{i}.wav"):
            voice = work / f"voice{i}.wav"
        fit = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
        if src and src.suffix.lower() in VIDEOS:
            inp, vf = ["-stream_loop", "-1", "-i", src], fit
            kinds.add("edited")
        elif src:
            inp, vf = ["-loop", "1", "-framerate", fps, "-i", src], fit
            if s.get("camera") == "zoom_in":
                vf += f",zoompan=z='min(zoom+0.0008,1.15)':d=1:x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':s={w}x{h}:fps={fps}"
            kinds.add("assembled")
        else:
            inp, vf = ["-f", "lavfi", "-i", f"color=c=0x{s.get('color', '#101820')[1:]}:s={w}x{h}:r={fps}"], "null"
            kinds.add("assembled")
        if s.get("text"):
            size = w // 14
            lines = textwrap.wrap(s["text"], width=int(w * 0.85 / (size * 0.6)))
            for n, line in enumerate(lines):  # one drawtext per line keeps each line centred
                (work / f"t{i}_{n}.txt").write_text(line, encoding="utf-8")
                y = f"(h-{len(lines) * size * 1.3})/2+{n * size * 1.3}"
                vf += (f",drawtext=fontfile=font.ttf:textfile=t{i}_{n}.txt:expansion=none:fontsize={size}:"
                       f"fontcolor=white:borderw=4:bordercolor=black:x=(w-text_w)/2:y={y}")
        vf += f",fps={fps},format=yuv420p,fade=t=in:d=0.25,fade=t=out:st={max(dur - 0.25, 0)}:d=0.25"
        audio = ["-i", voice] if voice else ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        seg = f"seg{i}.mp4"
        ffmpeg([*inp, *audio, "-map", "0:v:0", "-map", "1:a:0", "-vf", vf, "-af", "apad", "-t", dur,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-c:a", "aac", "-ar", "48000",
                "-ac", "2", seg], work)
        segments.append(seg)
        words = s.get("voiceover") or s.get("text")
        if words:
            srt.append(f"{len(srt) + 1}\n{_stamp(t)} --> {_stamp(t + dur)}\n{words}\n")
        t += dur
    (work / "list.txt").write_text("".join(f"file '{s}'\n" for s in segments))
    final = out_dir / "final.mp4"
    ffmpeg(["-f", "concat", "-i", "list.txt", "-c", "copy", "joined.mp4"], work)
    if board.get("music"):
        ffmpeg(["-i", "joined.mp4", "-stream_loop", "-1", "-i", (base / board["music"]).resolve(),
                "-filter_complex", "[1:a]volume=0.2[m];[0:a][m]amix=inputs=2:duration=first:normalize=0[a]",
                "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-shortest", final], work)
    else:
        shutil.copy(work / "joined.mp4", final)
    (out_dir / "subtitles.srt").write_text("\n".join(srt), encoding="utf-8")
    (out_dir / "caption.txt").write_text(f"{board.get('caption', '')}\n{' '.join(board.get('hashtags', []))}\n",
                                         encoding="utf-8")
    info = probe(final)
    video = [x for x in info["streams"] if x["codec_type"] == "video"]
    if not video or (video[0]["width"], video[0]["height"]) != (w, h) \
            or not any(x["codec_type"] == "audio" for x in info["streams"]) \
            or abs(float(info["format"]["duration"]) - t) > 1:
        raise StageError("export validation failed (size, audio or duration)")
    content = "contains generated media" if "generated" in kinds else \
        "edited footage" if "edited" in kinds else "assembled from stills/title cards (not AI video)"
    write_json(out_dir / "manifest.json", {"content_type": content, "width": w, "height": h,
                                           "duration_s": float(info["format"]["duration"])})
    return final, content


def probe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(p)],
                       capture_output=True, text=True)
    if r.returncode:
        raise StageError("ffprobe failed: " + r.stderr[-500:])
    return json.loads(r.stdout)


def template(brief, kind):
    types = json.loads((ROOT / "video" / "types.json").read_text(encoding="utf-8"))
    if kind not in types:
        raise ConfigError(f"type must be one of {list(types)}")
    missing = [k for k in ("product", "hook", "benefit", "cta") if not brief.get(k)]
    if missing:
        raise ConfigError(f"brief needs: {', '.join(missing)}")
    t = types[kind]
    return {"format": t["format"], "caption": f"{brief['product']}: {brief['benefit']}",
            "hashtags": brief.get("hashtags", []),
            "scenes": [{**b, "text": b["text"].format(**brief), "voiceover": b["text"].format(**brief)}
                       for b in t["scenes"]]}


def script(cfg, brief, kind):
    """Ask the local model for a storyboard; fall back to the template if unavailable or invalid."""
    from .serve import request
    fallback = template(brief, kind)
    try:
        r = request(f"http://127.0.0.1:{cfg['serve']['port']}/v1/chat/completions", {
            "temperature": 0.4, "max_tokens": 700, "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": "Rewrite the text and voiceover in this storyboard for the "
                          f"brief. Return only JSON with the same keys.\nBrief: {json.dumps(brief)}\n"
                          f"Storyboard: {json.dumps(fallback)}"}]}, timeout=300)
        board = json.loads(r["choices"][0]["message"]["content"])
        # Only take words from the model: it must not choose file paths or provider commands.
        for scene, new in zip(fallback["scenes"], board["scenes"]):
            for key in ("text", "voiceover"):
                if isinstance(new.get(key), str) and new[key].strip():
                    scene[key] = new[key][:200]
        return fallback, "model"
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        print(f"note: local model unavailable or invalid output ({type(e).__name__}); using template", file=sys.stderr)
        return fallback, "template"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vantyx.video")
    ap.add_argument("action", choices=["script", "render"])
    ap.add_argument("input", help="brief.json (script) or storyboard.json (render)")
    ap.add_argument("--type", default="product_ad")
    ap.add_argument("--out", default="artifacts/video")
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    try:
        src = Path(a.input)
        data = json.loads(src.read_text(encoding="utf-8"))
        if a.action == "render":
            final, content = render(data, src.parent, a.out)
            print(f"{final} ({content})")
        else:
            board, how = script(load_config(a.config), data, a.type)
            write_json(Path(a.out) / "storyboard.json", board)
            print(f"{Path(a.out) / 'storyboard.json'} (written by {how})")
        return 0
    except (StageError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return getattr(e, "code", 2)


if __name__ == "__main__":
    sys.exit(main())
