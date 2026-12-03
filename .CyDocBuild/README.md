# Documentation toolchain

The manual uses the local distribution of **CyDoc 0.2.0** from the official
[CyDoc project](https://github.com/MrMybal/CyDoc). Its archive is committed under
`vendor/`; do not replace it with an unrelated npm registry package.

With Node.js 22+ and npm, run from this directory:

```sh
npm ci
npm run build
npm run check
```

Edit `manual/en/` first, then fully translate the matching page in `manual/fr/`.
Keep page IDs, explicit anchors and parent IDs aligned. Increment `revision` and
the corresponding `sourceRevision` when changing meaning. The compiler checks
links, required locales and assets. Both build and check regenerate the export.
Never edit generated bundles or manifests directly.

Distribute the complete `../Documentation/` directory. Open its
`Documentation.html` directly in a browser; no server or Node.js is required
for reading. Documentation tooling and working records do not belong in the
human manual. Preserve generated dependency notices when distributing it.

CyDoc archive SHA-256:
`51ed2a5df1290a50ac8ec21db454637ebdea8c2225cb90376d19431580431628`.
