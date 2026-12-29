@echo off
rem Minimal stand-in for vcvars64.bat: vcvars itself fails here because it shells
rem out to vswhere.exe, which is not on PATH. Set the vars the MSVC toolchain needs.
set "MSVC_ROOT=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207"
set "WK_ROOT=C:\Program Files (x86)\Windows Kits\10"
rem Do NOT set INCLUDE: clang auto-detects the MSVC/UCRT include dirs, and setting
rem INCLUDE makes MSVC's intrin.h shadow clang's own intrinsic headers (hard error).
set "LIB=%MSVC_ROOT%\lib\x64;%WK_ROOT%\Lib\10.0.26100.0\um\x64;%WK_ROOT%\Lib\10.0.26100.0\ucrt\x64"
set "LIBPATH=%LIB%"
set "PATH=%PATH%;%MSVC_ROOT%\bin\Hostx64\x64;%COMSPEC%;C:\Program Files (x86)\Microsoft Visual Studio\Installer"
