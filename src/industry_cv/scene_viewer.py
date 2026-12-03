"""Export a local interactive Gaussian preview using caller-provided viewer assets."""

import json
import shutil
from pathlib import Path

import numpy as np

from .pipelines.gaussian_splatting import inspect_gaussian_ply


def export_gaussian_viewer(model, output, *, assets, eye, target, up):
    """Export only the model and page; serving is an explicit caller action.

    ``assets`` contains three.module.js and gaussian-splats-3d.module.js from
    Three.js / @mkkellogg/gaussian-splats-3d. No download or global server occurs.
    Camera vectors use the reconstruction's world coordinates.
    """
    vectors = np.asarray([eye, target, up], dtype=float)
    if vectors.shape != (3, 3) or not np.isfinite(vectors).all():
        raise ValueError("eye, target and up must be finite xyz vectors")
    direction = vectors[1] - vectors[0]
    if np.linalg.norm(np.cross(direction, vectors[2])) < 1e-10:
        raise ValueError("view direction and up must be nonzero and nonparallel")
    assets = Path(assets).resolve()
    names = ("three.module.js", "gaussian-splats-3d.module.js")
    for name in names:
        if not (assets / name).is_file():
            raise FileNotFoundError(assets / name)
    information = inspect_gaussian_ply(model)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in names:
        shutil.copyfile(assets / name, output / name)
    shutil.copyfile(model, output / "model.ply")
    information.update(
        eye=vectors[0].tolist(),
        target=vectors[1].tolist(),
        up=vectors[2].tolist(),
        metric_scale_verified=False,
        coverage_verified=False,
    )
    (output / "viewer.json").write_text(json.dumps(information, indent=2))
    page = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>3D reconstruction</title>
<style>html,body,#scene{margin:0;width:100%;height:100%;overflow:hidden;background:#18202a;color:#fff;font:15px system-ui}#status{position:absolute;z-index:3;top:14px;left:14px;max-width:65vw;padding:12px;background:#17202bd9;border-radius:8px}button{padding:8px;margin-left:12px;cursor:pointer}</style>
<script type="importmap">{"imports":{"three":"./three.module.js"}}</script>
<div id="scene"></div><div id="status"><span id="message">Loading reconstruction…</span><button id="reset">Reset view</button></div>
<script type="module">
import * as GS from './gaussian-splats-3d.module.js';
try {
 const info = await fetch('./viewer.json').then(r=>r.json());
 const viewer = new GS.Viewer({rootElement:document.getElementById('scene'),
  cameraUp:info.up, initialCameraPosition:info.eye, initialCameraLookAt:info.target,
  sharedMemoryForWorkers:false,gpuAcceleratedSort:false,sphericalHarmonicsDegree:1,antialiased:true});
 await viewer.addSplatScene('./model.ply',{splatAlphaRemovalThreshold:5,showLoadingUI:true});
 viewer.start();
 document.getElementById('message').textContent=`${info.gaussians.toLocaleString()} Gaussians · visual preview · scale unverified`;
 document.getElementById('reset').onclick=()=>{viewer.camera.position.fromArray(info.eye);viewer.controls.target.fromArray(info.target);viewer.camera.up.fromArray(info.up);viewer.controls.update();};
 window.sceneLoaded=true;
} catch(e) { document.getElementById('message').textContent=e.message; console.error(e); }
</script></html>"""
    (output / "index.html").write_text(page)
    return output / "index.html"
