import sys

# Force UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")

sample = "Hello, I am JED AI."
encoded = tokenizer.encode(sample)

print("Tokens:", encoded.tokens)
print("IDs:   ", encoded.ids)

# Round-trip decode test
decoded = tokenizer.decode(encoded.ids)
print("Decoded:", decoded)
print("Vocab size:", tokenizer.get_vocab_size())

assert decoded == sample, f"Round-trip mismatch: {decoded!r} != {sample!r}"
for tok in ("<pad>", "<eos>", "<|user|>", "<|assistant|>"):
    assert tokenizer.token_to_id(tok) is not None, f"Missing special token: {tok}"

print("\nAll OK!")