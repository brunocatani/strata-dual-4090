@echo off
rem Builds the patched strata-inkling engine on Windows.
rem
rem   build-windows.cmd <Strata checkout>
rem
rem The checkout is https://github.com/Niko1221/Strata.git at commit 2e87c08db18aa4577c22fd623d6ba53252719d63
rem with patches\0001-strata-inkling-engine.patch applied (git apply). Needs Visual Studio 2022 with the C++
rem workload, CMake, Ninja and the CUDA 13.0 toolkit. The engine is written to
rem <checkout>\build\src\inkling2\strata-inkling.exe; it needs cublas64_13.dll, cublasLt64_13.dll and VCOMP140.DLL
rem next to it. The logs are build-configure.log and build-compile.log in the checkout: do not redirect this
rem script's output into either file.
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >NUL
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
set "PATH=%CUDA_PATH%\bin;%PATH%"
cd /d "%~1"
where cl
cl 2>&1 | findstr /i "version"
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_INK_CUDA_ARCHS=89 "-DCUDAToolkit_ROOT=%CUDA_PATH%" "-DCMAKE_CUDA_COMPILER=%CUDA_PATH%/bin/nvcc.exe" > build-configure.log 2>&1
if errorlevel 1 (echo CONFIGURE FAILED & findstr /i "error" build-configure.log & exit /b 1)
cmake --build build --target strata-inkling -j 4> build-compile.log 2>&1
if errorlevel 1 (echo BUILD FAILED & findstr /i /c:"error" build-compile.log & exit /b 1)
dir /s /b build\strata-inkling.exe
