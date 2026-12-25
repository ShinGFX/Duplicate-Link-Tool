# -*- mode: python ; coding: utf-8 -*-

import sys
from pathlib import Path

BASE_DIR = Path(SPECPATH)
sys.path.insert(0, str(BASE_DIR / 'tools'))

from PyInstaller.config import CONF
from strip_notices import strip_code, strip_datas

# 前の組み立ての控えが残っていると中身が作り直されず、落とす前の文が残るので、毎回全部を組み立てる。
WORK_DIR = Path(CONF['workpath'])
for old_toc in WORK_DIR.glob('*.toc'):
    old_toc.unlink()

main_script = BASE_DIR / 'duplicate_link_tool_windows.py'
icon_path = BASE_DIR / 'assets' / 'duplicate_link_tool.ico'
version_info = BASE_DIR / 'version_info.txt'


a = Analysis(
    [str(main_script)],
    pathex=[str(BASE_DIR)],
    binaries=[],
    datas=[
        (str(icon_path), 'assets'),
    ],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)

# ライセンス文と著作権の表示は exe に入れず、LICENSES.txt に置く。
a.datas = strip_datas(a.datas, WORK_DIR / 'stripped')
modules = CONF['code_cache'][id(a.pure)]
for name, _, _ in a.pure:
    if modules.get(name) is not None:
        modules[name] = strip_code(modules[name])

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='DuplicateLinkTool',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    uac_admin=False,
    manifest=str(BASE_DIR / 'assets' / 'dlt_manifest.xml'),
    icon=str(icon_path),
    version=str(version_info),
)
