# ArgsWorld Web

Start a scene from a single image and prompt or from text alone. Move the camera to generate new views, with optional 3° interpolation between views. The viewer supports RGB depth points and 3D Gaussian splats. You can download the generated RGB video and, in Gaussian mode, the SPZ scene.

Use the repository's [Linux and CUDA setup](../README.md#setup). Installing the web dependencies from source requires Git and a C++ toolchain. The CUDA toolkit is needed if gsplat builds its CUDA extension on first use. Run the following from the repository root after placing the model and checkpoint under `weights/`.

```bash
python -m pip install -r requirements.txt -r web/requirements.txt
python web/server.py \
  --model_id weights/Wan2.2-TI2V-5B-Diffusers \
  --ckpt weights/argsworld.ckpt
```

Open [http://127.0.0.1:8780](http://127.0.0.1:8780) in a browser with WebGL2 support. Use `--device cuda:0` to choose a particular GPU or omit it for automatic selection. The server serializes inference on one GPU and keeps viewer sessions in memory.
