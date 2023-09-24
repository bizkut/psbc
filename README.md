# psbc

psbc is a SPIRV shader to PlayStation's Shader Binary compiler.

It's built on top of Mesa's NIR and ACO compilers.

**NOTES:**

- This has only been tested on a couple shaders so far, under a base PS4. Bugs are sure to be found within.
- Only Vertex and Pixel (Fragment) shaders are supported
- Vulkan descriptor sets work here by putting every set resource in a separate resource table
- Not all Shader Binary metadata is filled
- The resource table index generated in Shader Binary may be incorrect for some reason
- Shaders build with this probably won't work with emulators that depend on Shader Binary to be present and correct
- While you can build this as a library, it may not work well as such since the code is full of asserts and aborts, instead of passing errors to caller.

## Usage example

To build a SPIRV vertex shader:

```sh
psbc -s vertex -f ./input_vertex.spv -o ./output_vertex.sb 
```

## Building

You need the following to build:
- A C11 compiler with GNU extensions
- A C++17 compiler
- GNU Make
- Python 3 with py3-mako package
- [libgnm](https://gitgud.io/glue_sniffer_420/libgnm)'s headers (library code isn't actually needed)

## License

Most of this project's code is from Mesa, licensed under the MIT license. You may find more information in their respective source files.

The rest of it is also licensed under the MIT license, see [COPYING](COPYING) for more information.
