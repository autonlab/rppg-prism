# NATURE dataset

An outdoor benchmark for remote photoplethysmography (rPPG). We recorded **184 videos of 17 adults** across **11 conditions** to study how movement, lighting, accessories and camera distance affect heart rate estimates.

<p align="center">
  <a href="https://autonlab.org/rppg-prism/"><img src="docs/illustrations/protocol.gif" width="100%" alt="A participant sits 1 m to 3 m from a camera. The adjacent camera view cycles through all 11 recording conditions, highlighting each one in the grid below."></a>
  <br><sub>Illustration only. <a href="https://autonlab.org/rppg-prism/">Explore all 11 conditions interactively</a> on the project site.</sub>
</p>

**PRISM** estimates heart rate from RGB video without training. On NATURE, its mean absolute error was **3.99 bpm**, the lowest among the 13 methods we evaluated.

## Run PRISM

PRISM evaluates preprocessed RGB face crops against a synchronized reference pulse.

The [demo](tools/demo.py) generates a synthetic 72 bpm pulse and matching RGB frames locally. Run it from the repository root on Linux.

```bash
uv run --python 3.12 python tools/demo.py
```

[Install with pip](docs/evaluation.md#pip) · [Evaluate your own data](docs/evaluation.md#input-format)

## Citation

Cecilia Morales, Pushpak Agrawal, Kai Li, Fanurs C.E. Teh, Piotr Siciński, and Artur Dubrawski. 2027. **Training-Free, Real-Time Remote Heart-Rate Estimation for Outdoor and Resource-Constrained Deployment.** In *Proceedings of the AAAI Conference on Artificial Intelligence* (AAAI-27), Special Track on AI for Social Impact. Montréal, Canada. AAAI Press. [BibTeX](docs/paper.bib)

## License

[RAIL v1.1 and use restrictions](LICENSE.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
