# Third-party notices

The [repository license](LICENSE) is the original MIT notice for the project. Copyright notices and licenses for adapted components are preserved separately.

| Code | Attribution | License |
| --- | --- | --- |
| [Connector](uadfuse/teacher/models/modeling_connector.py) | Google AI and the HuggingFace Team, 2024. Adapted for the vision-language connector. | [Apache License 2.0](LICENSES/Apache-2.0.txt) |
| [Dynamic SD3 transformer](uadfuse/teacher/models/transformer_sd3_dynamic.py) and [scheduler helpers](uadfuse/teacher/models/scheduling.py) | Stability AI, the HuggingFace Team and the InstantX Team, 2024. Adapted for image conditioning and variable spatial sizes. | [Apache License 2.0](LICENSES/Apache-2.0.txt) |
| [SSIM and MS-SSIM](uadfuse/metrics/ssim.py) | Gongfan Fang, pytorch-msssim. Adapted for fusion metric inputs. | [MIT](LICENSES/pytorch-msssim-MIT.txt) |

The student implements a dual-encoder architecture based on Restormer. The teacher uses a Qwen3.5 vision-language model and a UniPic2 SD3.5 diffusion model. The project also uses ideas from DeepGen.

External packages, pretrained models and datasets have their own terms. The repository excludes pretrained model weights, training data and complete benchmarks. The [model card](https://huggingface.co/nonameplease/UADFuse) and [notices](https://huggingface.co/nonameplease/UADFuse/blob/main/NOTICE.txt) describe the separate weight release and applicable upstream licenses.

## Project page

The [paper](docs/assets/UADFuse.pdf), figures and selected evaluation examples are research materials. Their source and dataset terms remain applicable. See the [asset notes](docs/site.md) for the corresponding scenes. The local Inter Latin variable font is distributed under the [SIL Open Font License 1.1](docs/assets/fonts/OFL.txt).
