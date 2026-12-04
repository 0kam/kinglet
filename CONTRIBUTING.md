# Contributing

Thank you for helping. Bug reports, questions and small fixes are all welcome.

## Report a problem

Open an issue on [GitHub](https://github.com/0kam/kinglet/issues).
Please include:

- the output of `kinglet --version`;
- your operating system and Python version;
- the command or code you ran;
- the full error message.

If the problem depends on a recording, say whether you can share it.
Do not post recordings that contain people's voices or other private sounds.

## Change the code

```bash
git clone https://github.com/0kam/kinglet.git
cd kinglet
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[mcu]"
kinglet demo                                     # end-to-end check
python -m unittest discover tests -v
```

- Keep changes small and focused. Add a test that fails before your change.
- Lint with `ruff check --line-length 120 kinglet tests`.
- The core package depends only on numpy and onnxruntime. Please do not add dependencies.
- Results must not change: `kinglet demo` must still report `OK`.
- The code in `paper/` reproduces a manuscript. Leave it as it is.

By contributing you agree that your contribution is licensed under the Apache License 2.0.
