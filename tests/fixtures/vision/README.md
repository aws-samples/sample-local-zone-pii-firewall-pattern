# Vision test images (face and signature)

`tests/e2e/test_suite_vision_ocr.py` checks that the vision tier redacts faces and
signatures in the regions where they are. It reads `manifest.json` in this folder.
While there is no manifest, or it lists no image, that test **skips** and says why.

## Rules for an image

- It must be openly licensed: public domain, CC0, or a licence that allows
  redistribution in this repository (for example CC BY 4.0, with attribution).
- It must not show a real private individual. Use a published specimen document with
  a fictitious person, or a public-domain or CC0 image.
- Record the source and the licence in `manifest.json`, next to the file.

## manifest.json

```json
{
  "images": [
    {
      "file": "specimen-card.png",
      "source": "https://example.org/where-it-was-published",
      "licence": "CC0-1.0",
      "attribution": "",
      "regions": [
        {"type": "FACE", "box": [0.05, 0.20, 0.30, 0.60]},
        {"type": "SIGNATURE", "box": [0.55, 0.75, 0.90, 0.88]}
      ]
    }
  ]
}
```

`box` is normalized to the image size: `[x0, y0, x1, y1]`, each between 0 and 1.
The test wraps the image in a one-page PDF, uploads it, and compares each region of
the redacted rendition with the original: a BLUR policy must change the region, a
BOX policy must cover it with a dark box (the policy is read from the admin API).
