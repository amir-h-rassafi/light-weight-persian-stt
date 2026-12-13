# GitHub Pages and Hugging Face Spaces

GitHub Pages hosts the interface. A Docker Space runs speech recognition and speaker tracking.

1. Create a Docker Space with this repository and copy the [Space Dockerfile](../deploy/hf-spaces/Dockerfile) to the root as `Dockerfile`.
2. Check `https://<user>-<space>.hf.space/health`. The image downloads Koochik 0.9, speaker models and Silero during the build.
3. In GitHub **Settings → Pages**, publish `/docs` from `main`.
4. Open the [demo](https://amir-h-rassafi.github.io/light-weight-persian-stt/demo/) and enter the Space URL under **Backend**.

For browser-only inference, use the [Cloudflare guide](deploy-cloudflare.md).
