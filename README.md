# Arrow over Black Sand

A glowing arrow crosses a volcanic beach, throwing sand and spray into the air. Two small neural networks control the wake and how sunlight scatters through it. The scene runs entirely in WebGPU. Playback starts on the turn. The full 19-second loop follows the arrow from the dunes across the wet shoreline and out to sea.

A remake of [Arrow over Black Sand](https://github.com/arsrelate/arrow-over-black-sand) by **Relate Studio**, with art direction by [@artemhertz](https://x.com/artemhertz). The original scene, camera, procedural landscape and simulation data are used under the [MIT license](LICENSE).

## Run locally

From the repository root, run `python3 -m http.server 8000 --bind 127.0.0.1` and open [localhost:8000](http://localhost:8000) in a browser with WebGPU and hardware acceleration. No build or training is required.

- **Neural / Analytic** changes the air carrying the particles.
- **Neural Light** independently switches the key light on dust and mist between learned scattering and analytic shading. Pause during a turn to compare the same plume.
- **1–4** select cameras. Drag to orbit, scroll to zoom, and use **Space** to pause or resume.

## What fits in 5.4 KiB?

| Packed model | Bytes | What it does |
| --- | ---: | --- |
| [Air](assets/flow_weights_int8.bin) | 5,123 | Predicts local velocity from position along the path and time |
| [Light](assets/field.bin) | 368 | Predicts scattered light from position, density and light direction |
| **Total** | **5,491** | **5.362 KiB** |

The original [air cache](https://github.com/arsrelate/arrow-over-black-sand/blob/af776787128dd055f9f9044217ec9a99b562ccbb/air/list.js) contains **158,851,947 compressed bytes** across 124 frames. Its size divided by the air model is **31,007.6×**, or **28,929.5×** for both models together. Using the rounded 160 MiB comparison baseline gives 32,748.8× and 30,554.0× respectively. These ratios compare model payloads with the cache. They exclude code, metadata and runtime GPU buffers.

**Air.** A 40-wide network reuses a residual block twice, with time-dependent FiLM modulation. The 5,083 signed weights and biases share ten float32 scales. On 300,000 held-out samples, the packed model reached 0.7968 cosine similarity and 0.3362 m/s RMSE. [Full measurements](assets/flow_meta.json).

**Light.** An 8 → 32 → 1 network estimates local scattering in each moving gust. The 368-byte buffer includes 32 bytes of scale, bias and padding, 320 INT8 lighting coefficients and a 16-byte vortex head unused here. The packed shader scored **40.473 dB PSNR** (peak 2, MSE 0.00035873) on 2,048 held-out scalar targets traced with 512 paths each. This measures the field before display grading. It does not measure the full rendered image.

The renderer approximates each gust using its launch, wind and optical depth. It casts **zero runtime shadow rays**. Layered dust maps still handle extinction, and the ripples use surface normals and baked terrain visibility.

## Water and wet sand

The default 1,048,576 particles include 874,376 sand grains, 170,000 water drops and 4,200 mist particles. The renderer skips sand outside its lifetime. Both neural networks and their packed weights are unchanged.

At the waterline, two sheets lift off the lower wingtip. Holes spread through the film and leave thin strands between them. Each group of drops inherits the speed of its strand, then follows gravity and size-dependent drag. The faster the arrow travels, the more water breaks directly into mist. The simulation uses the same world clock as the camera take, so the spray holds its shape when paused.

A mirrored camera renders the coast, arrow with dust, and spray into separate half-resolution HDR textures. The main camera and mirror share the simulated drops. The mirror samples 22% of them and the full sheets and mist. The wake bends these reflections and leaves two ridges of foam across the wet sand and sea.

## Reproduce the checks

With Chrome installed, run `python3 -m pip install playwright pillow` in a virtual environment, then `python3 scripts/verify_and_proof.py`. The script checks the canvas context, controls, fixed-frame lighting changes and four camera takes. It also samples frame times at 1,048,576 and 2,097,152 particles.

To retrain the air model on Apple silicon, install NumPy, MLX and Node.js 22 or later. Clone the [upstream project](https://github.com/arsrelate/arrow-over-black-sand) into `.scratch/ref-arrow` at revision `af77678`, then run `python3 scripts/distill_air.py`. To retrain the light model independently, run `python3 scripts/train_light.py` with NumPy. Training overwrites the corresponding packed assets.
