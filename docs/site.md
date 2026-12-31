# UADFuse project page

The static site in [index.html](index.html) runs directly from disk or over HTTP. To serve it locally, run the following command at the repository root and visit [the local page](http://127.0.0.1:8000/).

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

The page uses `index.html`, `style.css`, `page.js`, `benchmarks.js` and `assets/`. Keep their relative paths. The site works offline without a build step, external scripts or an inference server.

## Explore the results

The gallery opens on an infrared image with stripe noise. Drag the divider or use the arrow keys to compare the input on the left with UADFuse on the right. Select **Visible** to switch the left side to the RGB camera. Use the thumbnails or arrows to change scenes.

The wide slider shows the same crop from both images. Use the expand button to see the full frame. **Three views** shows both inputs alongside the fused image. Hover or tap to magnify the same location in all three views. Click to pin the magnifier, use the arrow keys to move it and press Escape to release it.

## Paper and experiments

The [paper](assets/UADFuse.pdf) was accepted at AAAI 2027. The bilingual abstract on the site summarizes the paper. Keep the [BibTeX file](assets/UADFuse.bib) and the citation in `index.html` in sync when the proceedings page range and DOI become available.

[Table data](benchmarks.js) comes from Table 1, with scores shown to four decimal places. Lower values are preferred for N_abf. The other four metrics favor higher values. Detection and segmentation use Table 3. Efficiency ratios and inference times come from the computational efficiency section and Table 6. These are reported results, independent of local runs.

The paper describes nine ranking metrics. The [training guide](training.md) starts with three metrics. The DeMMI-RF table, gallery and [released student](../weights/README.md) use different checkpoints. For exact comparisons, use the checkpoint and settings from the corresponding experiment.

## Image sources

The [complete comparison](assets/comparison.pdf) is the original qualitative figure. The gallery uses the corresponding frames without the inset annotations, stored at their original resolution. Selection thumbnails are smaller WebP previews of the student output. All three views for a given scene must retain identical dimensions and alignment.

| Gallery file prefix | Source frame | Paper comparison row |
| --- | --- | --- |
| noise15 | LLVIP_250165 | 1 |
| noise25 | LLVIP_250316 | 2 |
| noise50 | LLVIP_250410 | 3 |
| blur | LLVIP_040033 | 4 |
| haze | LLVIP_070003 | 5 |
| stripe | LLVIP_220006 | 6 |
| dvtod | DVTOD_0935 | 7 |
| m3svd | M3SVD_1208_1734_05_960 | 8 |
| visdrone | VisDrone_0021 | 9 |

The diagrams in `assets/figures/` are PNG exports of the supplied framework, uncertainty, detection and segmentation PDFs. The first six examples use [LLVIP](https://bupt-ai-cz.github.io/LLVIP/) frames under its [non-commercial terms](https://github.com/bupt-ai-cz/LLVIP/blob/main/Term%20of%20Use%20and%20License.md). The examples retain the terms of their source datasets. Use these examples for research and respect the privacy of people shown.

## Editing and checks

Edit English copy and its Chinese translation together in `index.html` and `page.js`. For a new scene, add matching `-vi.jpg`, `-ir.jpg` and `-fused.png` files in `assets/scenes/`, a preview in `assets/thumbs/`, and an entry in the scenes array. If the default scene changes, update the initial three image links in the HTML.

After edits, inspect both languages on narrow and wide screens. Check that the slider and full-frame view retain the selected channel and divider position, the magnifier follows the same feature in all three images, each benchmark shows the expected values, and the PDF links and citation copy work.
