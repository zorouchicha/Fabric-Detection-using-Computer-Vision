# Dataset Source and License Record

- **Dataset**: Fabric Defect Detection Dataset (Roboflow export hosted on Mendeley Data)
- **Source URL**: https://data.mendeley.com/datasets/y62b4pfyz2/1
- **DOI**: 10.17632/y62b4pfyz2.1
- **License**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Usage Terms**: Creative Commons Attribution 4.0 International — free to share and adapt with attribution.
- **Categories Used (6 defect classes)**: Broken_button, Button_hike, Color_defect, Foreign_yarn, Hole, Sewing_error
- **Excluded Category**: `Whole-45qW` (Roboflow root supercategory artifact with 0 bounding-box annotations).
- **Leakage Prevention**: Explicit `_augmented_` files were excluded and remaining records were deduplicated by MD5 hash, Roboflow source base stem, and perceptual hash (pHash distance <= 6) prior to splitting so no near-duplicate variants cross `train`, `val`, or `test`.
