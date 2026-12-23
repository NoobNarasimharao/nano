from tokenizer.bpe import NanoTokenizer


tokenizer = NanoTokenizer.load(
    "artifacts/tokenizer/tokenizer.json"
)

print("Nano Tokenizer v1.0")

print(
    "Vocabulary size:",
    tokenizer.vocab_size
)

while True:

    text = input("\nEnter text: ")

    if text.lower() == "exit":
        break

    tokens = tokenizer.encode(text)

    print("Token IDs:", tokens)

    print("Token count:", len(tokens))

    print("UTF-8 bytes:", len(text.encode("utf-8")))

    print("Decoded:", tokenizer.decode(tokens))