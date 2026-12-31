from setuptools import Extension, setup
setup(name="piai-native-kernels", version="0.1.0",
      ext_modules=[Extension("piai.native._cpu", ["piai/native/_cpu.c"], extra_compile_args=["-O3"])])
