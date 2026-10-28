# libvosr

In-process VOSR: `src/vosr_lib.h` is the C ABI, `build/libvosr.a` the archive built by
`build.sh`, and this directory the Clang module map that lets a Swift target `import CVosr`.

`install.sh` links both into `~/Models/vosr2-current` (`libvosr.a`, `include -> ffi`), so a host
links against the installed reference instead of a producer checkout:

    xcrun swiftc -I ~/Models/vosr2-current/include -L ~/Models/vosr2-current -lvosr \
        -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO \
        -framework Accelerate -framework CoreFoundation ...

The archive contains Objective-C++ (ARC) objects, so it must be linked into the final image or a
dynamic library, not dlopened.
