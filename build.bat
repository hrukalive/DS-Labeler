@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist "build\venv\Scripts\python.exe" set "PY=build\venv\Scripts\python.exe"
set "NUITKA_CACHE_DIR=%CD%\build\nuitka-cache"
set "VCVARS=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not defined WindowsSdkDir if exist "%VCVARS%" call "%VCVARS%"

rem ONNX Runtime's Python binding includes the inference engine. Keep DirectML.
"%PY%" -m nuitka --mode=onefile --enable-plugin=pyside6 --windows-console-mode=disable ^
    --msvc=14.3 --lto=no --jobs=6 --include-windows-runtime-dlls=yes ^
    --noinclude-qt-plugins=tls,printsupport,imageformats,iconengines --noinclude-qt-translations ^
    --nofollow-import-to=PySide6.QtNetwork,numpy.random,_ssl,_hashlib ^
    --noinclude-dlls=onnxruntime/capi/onnxruntime.dll ^
    --include-data-dir=assets/dictionaries=assets/dictionaries ^
    --output-dir=build/release --output-filename=DS-Labeler.exe app/main.py
if errorlevel 1 exit /b 1

if not exist dist mkdir dist
copy /y "build\release\DS-Labeler.exe" "dist\DS-Labeler.exe" >nul || exit /b 1
echo Built dist\DS-Labeler.exe. Keep external models in dist\models.
