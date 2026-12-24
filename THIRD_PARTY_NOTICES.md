# Third-party notices

ComfyUI and the following dependencies are installed separately. The node repository ships Bravikron’s Python source and ten font families. The model artifacts below are for the separate RPG Icon Generator workflow and are installed independently.

| Component | Upstream license and source |
| --- | --- |
| ComfyUI and frontend | GPL-3.0. [ComfyUI license](https://github.com/Comfy-Org/ComfyUI/blob/master/LICENSE) · [Frontend](https://github.com/Comfy-Org/ComfyUI_frontend) |
| FLUX.2 Klein 4B distilled FP8 | Apache-2.0. [Black Forest Labs model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8) |
| FLUX.2 VAE and Qwen3 4B splits | Apache-2.0 as listed by the model distributors. [Comfy Org package](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B) · [Qwen model card](https://huggingface.co/Qwen/Qwen3-4B) |
| Python | Python Software Foundation license. [Python license](https://docs.python.org/3/license.html) |
| PyTorch, NumPy and SciPy | BSD-style terms with their respective upstream notices. NumPy 2.5.5 also lists 0BSD, MIT, Zlib and CC0-1.0. [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) · [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) · [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) |
| OpenCV (any `opencv-python` build you already have) | Apache-2.0 for OpenCV; the wheels ship further notices. [opencv-python](https://github.com/opencv/opencv-python) |
| Depth Anything 3 Mono Large (optional, not bundled) | Apache-2.0 as listed on its [model card](https://huggingface.co/depth-anything/DA3MONO-LARGE). Used only to make the depth input of Film Finish. |
| Yeseva One, Alegreya SC and Alegreya Sans (bundled in `fonts/`, unmodified) | SIL Open Font License 1.1. The licence text of each font is next to it in [fonts](fonts). Source: [Google Fonts](https://github.com/google/fonts) |
| Alice, Amatic SC, Jura, Kurale, Oswald, Philosopher and Rubik (bundled in `fonts/`) | SIL Open Font License 1.1. The licence text of each font is next to it in [fonts](fonts). Sources: [Alice](https://github.com/cyrealtype/Alice) · [Amatic SC](https://github.com/googlefonts/AmaticSC) · [Jura](https://github.com/ossobuffo/jura) · [Kurale](https://github.com/google/fonts/tree/main/ofl/kurale) · [Oswald](https://github.com/googlefonts/OswaldFont) · [Philosopher](https://github.com/alexeiva/philosopher) · [Rubik](https://github.com/googlefonts/rubik) |
| Pillow | MIT-CMU for Pillow 13.0.0, with upstream bundled-library notices where applicable. [Pillow license](https://github.com/python-pillow/Pillow/blob/main/LICENSE) |

The original Bravikron node source, except `frames.py`, is distributed under the [MIT License](LICENSE). `frames.py` is under [LICENSE-ASSETS.md](LICENSE-ASSETS.md). The node source calls ComfyUI’s standard `folder_paths` helper. ComfyUI and the separately installed dependencies retain their upstream licenses. See [NOTICE](NOTICE). Earlier GPL-3.0 and MIT grants remain in effect for copies received under those terms.
