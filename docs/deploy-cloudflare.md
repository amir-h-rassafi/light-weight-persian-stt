# Cloudflare deployment

Cloudflare serves [Live Studio](https://stt.rassafi.com) from `docs/demo/`. The browser downloads and caches the model on first use.

Install the [local dependencies](../README.md#run-the-server-locally) and Node.js. Put the [v2 checkpoint and Silero model](live-mic.md#local-server-files) in place. From the repository root, run

```sh
uv run python scripts/export_onnx.py --checkpoint checkpoints/v2
uv run python scripts/prepare_browser_models.py
npx wrangler deploy
```

The packaging script splits the encoder into 20 MiB files and adds the WebAssembly runtime. Keep the [isolation headers](demo/_headers) and [asset directory](../wrangler.jsonc) together.

## Optional server

For speaker labels, start the local server and run `cloudflared tunnel --url http://127.0.0.1:8000`. Paste the generated HTTPS address into **Backend** in Studio.
