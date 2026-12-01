# Third-party notices

The MIT license in `LICENSE` covers MeRM's own code. The components below keep their own licenses.

| Component | Location | Origin | License |
| --- | --- | --- | --- |
| Hunyuan3D-2.1 ShapeVAE (subset) | `src/merm/_vendor/hunyuan3d_vae/` | [Tencent-Hunyuan/Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1), see `SOURCE.json` | Tencent Hunyuan 3D 2.1 Community License (`LICENSE`, `NOTICE` in that directory) |
| Sparse tensor modules | `src/merm/nn/sparse/` | adapted from [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | MIT, © Microsoft Corporation (`src/merm/nn/sparse/LICENSE`) |
| FlexiCubes | `src/merm/representations/flexicubes/` | NVIDIA FlexiCubes ([nv-tlabs/FlexiCubes](https://github.com/nv-tlabs/FlexiCubes)) | Apache-2.0 (`LICENSE.txt` in that directory) |
| Perceptual loss | `src/merm/losses/image.py` | adapted from Crowdsampling-the-Plenoptic-Function and Long-LRM | see the source links in the file |

External dependencies installed separately: [TRELLIS.2 / o-voxel / CuMesh / FlexGEMM](https://github.com/illusive-chase/TRELLIS.2)
(MIT, forks of Microsoft's TRELLIS.2 and JeffreyXiang's libraries), [nvdiffrast](https://github.com/NVlabs/nvdiffrast)
(NVIDIA Source Code License (1-Way Commercial)), xformers (BSD-3-Clause).

## Pretrained models and data

- **MeRM weights** ([illusive-chase/MeRM](https://huggingface.co/illusive-chase/MeRM)) are released under
  MIT, like the code.
- The **VecSet** backend regresses latents of, and decodes with, the Hunyuan3D-2.1 ShapeVAE. Using it is
  additionally subject to the [Tencent Hunyuan 3D 2.1 Community License](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE),
  which among other things does not apply in the European Union, the United Kingdom and South Korea.
  Check that your use complies before using the VecSet backend.
- The **SLAT** backend uses the TRELLIS.2 shape VAE ([microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B), MIT).
- **GSO** renders are derived from [Google Scanned Objects](https://goo.gle/scanned-objects) (CC BY 4.0).
- **Stanford-ORB** data are derived from [Stanford-ORB](https://stanfordorb.github.io); follow the
  original dataset's terms.
