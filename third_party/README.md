# Third-party code

Everything Cy3DGNE builds or includes from outside is here, with its licence, so that a build never
downloads anything (`FETCHCONTENT_FULLY_DISCONNECTED=ON` works out of the box). Vulkan headers and
volk come from CyNNL (`CyNNL/third_party`), which Cy3DGNE builds against.

| Directory | Project | Version | Licence | Used by |
|---|---|---|---|---|
| `doctest/` | [doctest](https://github.com/doctest/doctest) (`doctest.h`) | 2.4.11 (the copy of CyNNL 0.4.0) | MIT (`LICENSE.txt`) | tests only |

To update one: replace the files, keep the licence, change the version in this table and in
`docs/BuildManifest.md`.
