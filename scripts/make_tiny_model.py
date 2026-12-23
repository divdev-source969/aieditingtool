"""SMOKE TEST ONLY: build a tiny Qwen3-architecture model with the real Qwen3 tokenizer and make it
memorise the smoke examples, so the whole pipeline can be executed on a small CPU machine.
It is NOT VANTYX AI and knows nothing."""
import hashlib, io, sys, tarfile, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
URL = "https://registry.npmjs.org/@lenml/tokenizer-qwen3/-/tokenizer-qwen3-3.7.2.tgz"
SHA = "c2b155e0a992e33b950ff75fd5d8b1e2a19f65da5d4cfc03897fe54eecd42da4"


def main():
    import torch
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM, set_seed
    from vantyx import data, train
    out = ROOT / "artifacts" / "smoke" / "tiny-base"
    out.mkdir(parents=True, exist_ok=True)
    raw = urllib.request.urlopen(URL).read()
    if hashlib.sha256(raw).hexdigest() != SHA:
        sys.exit("tokenizer checksum mismatch")
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        for name in ("tokenizer.json", "tokenizer_config.json"):
            (out / name).write_bytes(tar.extractfile(f"package/models/{name}").read())
    set_seed(0)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    tok = AutoTokenizer.from_pretrained(out)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(tok), hidden_size=256, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, max_position_embeddings=8192,
        tie_word_embeddings=True, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id))
    samples = []
    for f in ("smoke_marketing.jsonl", "smoke_automation.jsonl"):
        for _, rec in data.read_file(ROOT / "datasets" / "examples" / f):
            samples += train.encode(tok, data.normalise(rec), 512)[0]
    collate = train._collate(tok.pad_token_id)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0)
    model.train()
    # One sample per step: batching this vocabulary (151k) runs out of memory on a 4 GB machine.
    for epoch in range(80):
        worst = 0.0
        for sample in samples:
            b = collate([sample])
            labels = b["labels"][:, 1:]
            keep = labels != -100  # project only answer tokens onto the 151k vocabulary (much faster)
            hidden = model.model(b["input_ids"]).last_hidden_state[:, :-1][keep]
            loss = torch.nn.functional.cross_entropy(model.lm_head(hidden), labels[keep])
            opt.zero_grad()
            loss.backward()
            opt.step()
            worst = max(worst, loss.item())
        if epoch % 5 == 0:
            print(f"epoch {epoch} worst loss {worst:.4f}", flush=True)
        if worst < 0.02:
            break
    model.save_pretrained(out)
    print("tiny base saved to", out)


if __name__ == "__main__":
    main()
