# Vision2Braille web edition

The static dashboard runs with GitHub Pages or another HTTPS static host. It uses a browser camera with MediaPipe Hands, the existing production 5-neighbor Euclidean classifier, the virtual Braille cell, word suggestions, local vocabulary and reader-paced playback. Camera images and saved phrases stay in your browser. The MediaPipe library and its hand tracking assets load from a version-pinned CDN on first camera use.

## Run locally

From the repository root, start a static server (Python 3 or an equivalent HTTP server):

```powershell
python -m http.server 8000 --directory docs
```

Open `http://localhost:8000/` and select **Start camera**. Camera permission is required. The simulator and custom text playback also work without a camera.

Optional physical Braille output uses Web Serial in supported desktop browsers such as Chrome or Edge. Connect the flashed ESP32 by USB, close other serial terminals, choose **Connect ESP32 (USB)** in Hardware & diagnostics, then select its port. Enable Live Cell to stream recognized letters. Emergency Stop sends `STOP` to the connected board; the firmware and its physical controls are unchanged.

## Rebuild after training or dashboard edits

Run `node build-web.mjs` from the repository root with Node.js installed. The builder exports the local `model/classifier.pkl` into native binary numeric arrays without loading executable pickle code, copies the existing static dashboard assets and dictionary, and renders the Flask template as static HTML. The exporter validates the current production model's pickle layout. Commit the updated `docs/` files to the publishing branch after rebuilding. The original Flask dashboard remains available using `python dashboard/app.py`.

## Free GitHub Pages hosting

In the repository's Settings → Pages, choose **Deploy from a branch**, select `main` and `/docs`, and save. The site URL is `https://07aranya.github.io/vision-2-braille/` after GitHub finishes publishing. GitHub supplies HTTPS and hosts the static assets without a server process.
