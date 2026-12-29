# Scoped dependency audit warnings

The owner authorized these two advisory IDs as warnings. CI continues to fail
for other findings. The audit runs on Linux without installing native packages.
MLX requirements are fully pinned without platform markers; the backend audit
includes every registry package/version from uv.lock, including other platforms.

- CVE-2026-137940 affects Pillow ImageMath integer divide/modulo on signed
  mode-I pixels. LTX uses image loading, orientation, conversion and resizing,
  and does not call ImageMath. Pillow 13.1.0 is identified as the fix and is
  awaiting release. Remove this exception when that release is usable or before
  introducing ImageMath expressions.
  [Pillow advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9)
- CVE-2026-145808 affects the optional Transformers serve command's model-loading
  and transcription endpoints. LTX runs its own FastAPI application and local
  model pipelines and does not launch Transformers serve. The backend now locks the
  patched Transformers 5.27 release and adapts Gemma per-layer rotary buffers.
  This warning remains for the separate MLX graph, which pins Hugging Face Hub
  below 2 while the patched Transformers release requires Hub 2.4. Remove the exception when those
  compatibility constraints can be upgraded or before introducing Transformers
  serve.
  [Transformers advisory](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6)
