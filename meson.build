project('curve', 'cpp',
  default_options : ['buildtype=release', 'b_ndebug=if-release', 'cpp_std=c++17'],
  meson_version : '>=0.63.0',
  version : '4.0'
)

# One plugin file for the VapourSynth API 4 entry point (VapourSynthPluginInit2).
# The API 4 headers are bundled (same layout as the VapourSynth SDK) and there
# is no link dependency on libvapoursynth: the plugin exports
# VapourSynthPluginInit2 and the host loads it at runtime.
incs = include_directories('vapoursynth', 'src')

cxx = meson.get_compiler('cpp')
cpu = host_machine.cpu_family()
msvc = cxx.get_argument_syntax() == 'msvc'

if msvc
  add_project_arguments('/fp:precise', language : 'cpp')
else
  add_project_arguments('-Wall', '-ffp-contract=off', language : 'cpp')
  if host_machine.system() == 'windows'
    # MinGW/clang-mingw: statically link the runtime libraries so the plugin
    # DLL only depends on Windows system DLLs. VapourSynth's loader does not
    # search PATH for dependencies, so shared libgcc/libstdc++/winpthread
    # would make the plugin fail to load outside a MinGW environment.
    add_global_link_arguments(['-static'], language : 'cpp')
  endif
endif

# Each SIMD level is its own static library so that only its kernels are built
# with the wider instruction set; the level is picked at run time.
simd_libs = []

if cpu == 'x86_64' or cpu == 'x86'
  simd_libs += static_library('curve_avx', 'src/curve_x86_avx.cpp',
    include_directories : incs,
    cpp_args : msvc ? ['/arch:AVX'] : ['-mavx', '-mssse3'],
    gnu_symbol_visibility : 'hidden')
  simd_libs += static_library('curve_avx2', 'src/curve_x86_avx2.cpp',
    include_directories : incs,
    cpp_args : msvc ? ['/arch:AVX2'] : ['-mavx2'],
    gnu_symbol_visibility : 'hidden')
elif cpu == 'aarch64'
  # NEON is baseline on AArch64: no extra flags needed.
  simd_libs += static_library('curve_neon', 'src/curve_neon.cpp',
    include_directories : incs,
    gnu_symbol_visibility : 'hidden')
endif

core = static_library('curve_core', 'src/curve_simd.cpp',
  include_directories : incs,
  link_with : simd_libs,
  gnu_symbol_visibility : 'hidden')

# VapourSynth only autoloads *.dylib on macOS, while Meson defaults to *.so for modules.
module_kwargs = {}
if host_machine.system() == 'darwin'
  module_kwargs += {'name_suffix' : 'dylib'}
endif

if get_option('python_package')
  # Same layout as the VapourSynth PyPI package autoloads from: site-packages/vapoursynth/plugins
  py = import('python').find_installation(pure : false)
  install_dir = join_paths(py.get_install_dir(), 'vapoursynth', 'plugins')
else
  install_dir = join_paths(get_option('prefix'), get_option('libdir'), 'vapoursynth')
endif

shared_module('curve', 'src/curve_vs.cpp',
  include_directories : incs,
  link_with : core,
  name_prefix : '',
  install : true,
  install_dir : install_dir,
  gnu_symbol_visibility : 'hidden',
  kwargs : module_kwargs
)

# Host-independent check: every SIMD kernel against the scalar code.
test_core = executable('test_kernels', 'test/test_kernels.cpp',
  include_directories : incs,
  link_with : core)
test('kernels', test_core)
