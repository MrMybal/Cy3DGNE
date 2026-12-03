# Cy3DGNE 0.1.0

Status: source distribution. No packaged binary release is provided by this
repository at this version. CyDoc 0.2.0 is the documentation tool version;
CyNNL 0.3+ is a separate dependency.

## Available in the sources

- C++20 CPU enhancement and model serialization.
- Optional Vulkan 1.3/Slang enhancement, recording into a host-owned context.
- Bounded 13-channel residuals from a four-level, 48-feature G-buffer pyramid.
- Independent structure/tone controls, temporal history and model blending.
- CPU/GPU distillation CLI, demonstration scene and benchmark image exports.
- English/French offline manual generated with CyDoc 0.2.0.

## Known limitations

- The training CLI uses the included scene. Custom datasets require paired
  frames through the C++ API.
- Summary quality metrics evaluate the first training view; the SSIM variant
  is nonstandard. These metrics do not establish unseen-view quality.
- GPU paths depend on enabled device features and model compatibility.
- Installed CyNNL packages without `cynnl::vk_headless` omit Vulkan tests and
  benchmarks. Source integration provides that target.
- No binary compatibility or platform certification is declared here.

There is no separate confirmed-bug list in these notes. Report reproducible
problems through [GitHub Issues](https://github.com/MrMybal/Cy3DGNE/issues).
