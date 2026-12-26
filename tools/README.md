# FireEngine FBX importer

This folder contains the standalone FBX-to-GMesh v4 converter.

## Required dependency folders

From the FireEngine project root, provide these source files:

```text
external/
  ufbx/
    ufbx.h
    ufbx.c
  meshoptimizer/
    src/
      meshoptimizer.h
      meshoptimizer.cpp
tools/
  CMakeLists.txt
  fbx_import.cpp
  gmesh.h
  README.md
```

The `gmesh.h` in this folder is the GMesh v4 header used by this importer.

Clone the dependencies from the FireEngine project root:

```powershell
git clone https://github.com/ufbx/ufbx.git external/ufbx
git clone https://github.com/zeux/meshoptimizer.git external/meshoptimizer
```

## Build

Run from the FireEngine project root:

```powershell
cmake -S tools -B out/fbx-import-build -DCMAKE_BUILD_TYPE=Release
cmake --build out/fbx-import-build --config Release
```

The executable will be produced under `out/fbx-import-build` (the exact
configuration subfolder depends on the CMake generator).

## Convert an FBX

```powershell
out/fbx-import-build/Release/fbx_import.exe "path\\model.fbx" "path\\model.gmesh"
```

For a single-configuration generator, the executable may instead be at
`out/fbx-import-build/fbx_import.exe`.

This converter imports static polygon meshes, node transforms, normals,
tangents, material-index submeshes, and up to two UV sets. It does not import
skinning, blend shapes, animation, cameras, lights, or material textures.
