"""Fetch the pinned llama.cpp: prebuilt CPU binaries + converter source, into vendor/llama.cpp."""
import hashlib, io, platform, shutil, subprocess, sys, tarfile, urllib.request, zipfile
from pathlib import Path

TAG = "b13400"
COMMIT = "e14727229fb6b5abacc03f2e4d77e02a3f30b861"
ROOT = Path(__file__).resolve().parents[1] / "vendor" / "llama.cpp"
ASSETS = {"Linux": (f"llama-{TAG}-bin-ubuntu-x64.tar.gz", "54e6567e1b9026cb2f1d949a13060e035bc737ed6191d8ec80be4ea38221e277"),
          "Windows": (f"llama-{TAG}-bin-win-cpu-x64.zip", "b512ab4eeadbe20b5f6702d7495b72baeb081cbd82b0dd8247167675be0c187e")}


def main():
    system = platform.system()
    if system not in ASSETS or platform.machine().lower() not in ("x86_64", "amd64"):
        sys.exit("No pinned binary for this platform: build llama.cpp tag " + TAG + " and set llama_dir.")
    name, digest = ASSETS[system]
    data = urllib.request.urlopen(f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/{name}").read()
    if hashlib.sha256(data).hexdigest() != digest:
        sys.exit("checksum mismatch: refusing to install")
    tmp = ROOT / "unpack"
    shutil.rmtree(ROOT, ignore_errors=True)
    tmp.mkdir(parents=True)
    if name.endswith(".zip"):
        zipfile.ZipFile(io.BytesIO(data)).extractall(tmp)
    else:
        tarfile.open(fileobj=io.BytesIO(data)).extractall(tmp, filter="data")
    exe = "llama-server.exe" if system == "Windows" else "llama-server"
    next(tmp.rglob(exe)).parent.rename(ROOT / "bin")
    shutil.rmtree(tmp, ignore_errors=True)
    src = ROOT / "src"
    subprocess.run(["git", "clone", "--depth", "1", "--branch", TAG,
                    "https://github.com/ggml-org/llama.cpp", str(src)], check=True)
    head = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    if head.stdout.strip() != COMMIT:
        sys.exit("source commit does not match the pinned commit")
    print("installed llama.cpp", TAG, "into", ROOT)


if __name__ == "__main__":
    main()
