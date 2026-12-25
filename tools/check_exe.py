# -*- coding: utf-8 -*-
"""PyInstaller の exe を圧縮された中身まで開き、ライセンス文と著作権の表示を探す。

使い方: .venv\\Scripts\\python.exe -I -X utf8 tools\\check_exe.py [exe] [--list]
見つかれば 1 で終わる。残してよい所（ALLOWED）は分けて出す。
--list を付けると、入っている物の名前と大きさも出す。
"""
import io
import marshal
import re
import sys
import types
import zipfile
from pathlib import Path

from PyInstaller.archive.readers import CArchiveReader

WORDS = re.compile(
    rb'copyright|\(c\) ?(?:19|20)\d\d|(?:\xc2)?\xa9 ?(?:19|20)\d\d|licen[sc]|permission is hereby|all rights reserved'
    rb'|warrant(?:y|ies)|redistribut|(?-i:\bGPL\b)|GNU General|Mozilla Public|terms of use'
    rb'|\xe3\x83\xa9\xe3\x82\xa4\xe3\x82\xbb\xe3\x83\xb3\xe3\x82\xb9|\xe8\x91\x97\xe4\xbd\x9c\xe6\xa8\xa9',
    re.I,
)

HEAD = 'exe の本体（起動用の部品とリソース）'

# 残してよい文字。理由は README.md の「ライセンス文の置き場所」にある。
ALLOWED = [
    ('組み立てていない DLL・PYD', re.compile(r'\.(?:dll|pyd)$', re.I), re.compile(rb'')),
    ('起動用の部品に入っている zlib', re.compile(HEAD), re.compile(rb'(?:in|de)flate [\d.]+ Copyright 1995-20\d\d ')),
    ('自分の名前だけの著作権の欄', re.compile(HEAD), re.compile(rb'LegalCopyright[^\w]*2026 ShinGFX')),
    ('変数の名前', re.compile(r'^PYZ'), re.compile(rb'^__copyright__$')),
    ('文字の名前の表', re.compile(r'mkpsenc\.tcl$'), re.compile(rb'[0-9A-F]{4} copyright')),
]


def allowed(name: str, data: bytes, hit) -> str:
    """残してよい理由を返す。無ければ空の文字列。"""
    for reason, where, what in ALLOWED:
        if where.search(name) and any(
            found.start() <= hit.start() and hit.end() <= found.end() or not what.pattern
            for found in what.finditer(data, max(0, hit.start() - 60), hit.end() + 60)
        ):
            return reason
    return ''


def code_strings(code: types.CodeType, where: str = ''):
    """コードの定数と名前を、入れ子までたどって返す。"""
    where = f'{where}.{code.co_name}' if where else code.co_name
    stack = [code.co_consts, code.co_names, code.co_varnames]
    while stack:
        value = stack.pop()
        if isinstance(value, types.CodeType):
            yield from code_strings(value, where)
        elif isinstance(value, (tuple, frozenset)):
            stack.extend(value)
        elif isinstance(value, str):
            yield where, value.encode('utf-8', 'surrogatepass')
        elif isinstance(value, bytes):
            yield where, value


def entries(exe: Path):
    """(名前, 場所, 中身) を、入れ子の書庫まで開いて返す。"""
    archive = CArchiveReader(str(exe))
    first = min(entry[0] for entry in archive.toc.values()) + archive._start_offset
    # リソースの文字は UTF-16 なので、間の 0 を除いて探す
    yield HEAD, '', exe.read_bytes()[:first].replace(b'\0', b'')
    for name, entry in archive.toc.items():
        kind = entry[4]
        if kind == 'z':
            pyz = archive.open_embedded_archive(name)
            for module in pyz.toc:
                code = pyz.extract(module)
                if isinstance(code, types.CodeType):
                    for where, text in code_strings(code):
                        yield f'{name}/{module}', where, text
            continue
        data = archive.extract(name)
        if kind in 'sm':
            for where, text in code_strings(marshal.loads(data)):
                yield name, where, text
        elif name.endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(data)) as inner:
                for member in inner.namelist():
                    body = inner.read(member)
                    if member.endswith('.pyc'):
                        for where, text in code_strings(marshal.loads(body[16:])):
                            yield f'{name}/{member}', where, text
                    else:
                        yield f'{name}/{member}', '', body
        else:
            yield name, '', data


def main() -> int:
    args = [a for a in sys.argv[1:] if a != '--list']
    exe = Path(args[0]) if args else Path(__file__).resolve().parent.parent / 'dist' / 'DuplicateLinkTool.exe'
    if '--list' in sys.argv:
        for name, entry in sorted(CArchiveReader(str(exe)).toc.items()):
            print(f'{entry[1]:>9} {entry[2]:>9} {entry[4]} {name}')
    counted, bad, kept = set(), 0, 0
    for name, where, data in entries(exe):
        counted.add(name)
        for hit in WORDS.finditer(data):
            around = data[max(0, hit.start() - 50):hit.end() + 60]
            shown = re.sub(r'[^\x20-\x7e\u3000-\u9fff\uff00-\uffef]+', ' ', around.decode('utf-8', 'replace'))
            reason = allowed(name, data, hit)
            kept += bool(reason)
            bad += not reason
            print(f"{'残してよい（' + reason + '）' if reason else '見つかった'} | {name} | {where} | {shown}")
    print(f'{exe}: {exe.stat().st_size:,} バイト、調べた物 {len(counted)} 個、見つかった {bad} 件、残してよい {kept} 件')
    return int(bad > 0)


if __name__ == '__main__':
    sys.exit(main())
