# Third-party sources

Skua depends on the Python packages in [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock). The following upstream projects provide integrations or assets acquired separately. Their terms apply to those components.

- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) runs workflow graphs against checkpoints supplied by the user.
- [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet) supplies the optional face detector. Skua verifies the pinned download before using it.
- [Diffusers DreamBooth training script](https://github.com/huggingface/diffusers/blob/v0.40.0/examples/dreambooth/train_dreambooth_lora_sdxl.py), [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0), and [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) are used by the optional LoRA training path.
- [WD SwinV2 tagger](https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3) supplies model weights and tag names for optional dataset tagging.

The repository includes synthetic mock generation code and example configuration. ComfyUI, inference and training weights, and provider credentials are installed or configured separately.
