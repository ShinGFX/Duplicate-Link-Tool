# -*- coding: utf-8 -*-
"""exe に入れる部品の写しから、ライセンス文と著作権の表示を落とす。

DuplicateLinkTool.spec が組み立てるときに使う。元の Python の環境のファイルは読むだけで、書き換えない。
落とした表示は、リポジトリの LICENSES.txt に載せてある。
"""
import re
import types
import zipfile
from importlib.util import MAGIC_NUMBER
from pathlib import Path

NOTICE = re.compile(
    r'copyright:?\s+(?:\(c\)|\d{4}|cnri)|\(c\)\s+(?:copyright|\d{4})|all rights reserved|license\.terms', re.I
)

# 画面の部品が使わないファイル。msgcat は Tk が起動のときに読むので残す。
UNUSED = re.compile(r'^(?:_tk_data/(?:license\.terms|images/)|tcl8/(?!8\.5/msgcat-))')


def strip_tcl(source: bytes) -> bytes:
    """表示を含む注釈のかたまり（# で始まる行の続き）を丸ごと外す。命令の行には触れない。"""
    kept, block = [], []

    def flush():
        text = b''.join(block)
        if NOTICE.search(text.decode('latin-1')):
            # 行末の \ は次の行まで注釈を続けるので、外すと次の行が命令に変わる
            if text.rstrip(b'\r\n').endswith(b'\\'):
                raise ValueError('続きの行がある注釈は外せません')
        else:
            kept.append(text)
        block.clear()

    for line in source.splitlines(keepends=True):
        if line.lstrip().startswith(b'#'):
            block.append(line)
        else:
            flush()
            kept.append(line)
    flush()
    return b''.join(kept)


def strip_code(code: types.CodeType) -> types.CodeType:
    """表示を含む文字列（説明文と __copyright__ の値）を空にする。"""
    def clean(value):
        if isinstance(value, types.CodeType):
            return strip_code(value)
        if isinstance(value, str) and NOTICE.search(value):
            return ''
        return value

    return code.replace(co_consts=tuple(clean(value) for value in code.co_consts))


def strip_library_zip(source: Path, target: Path) -> None:
    """base_library.zip の写しを、表示を落として作る。"""
    import marshal

    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target, 'w') as new:
        for info in old.infolist():
            data = old.read(info)
            if data[:4] != MAGIC_NUMBER:
                raise ValueError(f'想定と違う形式です: {info.filename}')
            new.writestr(info, data[:16] + marshal.dumps(strip_code(marshal.loads(data[16:]))))


def strip_datas(datas: list, folder: Path) -> list:
    """入れるファイルの一覧から使わないものを外し、残りは表示を落とした写しに差し替える。"""
    result = []
    for name, source, kind in datas:
        path = name.replace('\\', '/')
        if UNUSED.match(path):
            continue
        if path == 'base_library.zip':
            copy = folder / path
            copy.parent.mkdir(parents=True, exist_ok=True)
            strip_library_zip(Path(source), copy)
            source = str(copy)
        elif path.endswith(('.tcl', '.tm', '.msg')):
            before = Path(source).read_bytes()
            after = strip_tcl(before)
            if after != before:
                copy = folder / path
                copy.parent.mkdir(parents=True, exist_ok=True)
                copy.write_bytes(after)
                source = str(copy)
        result.append((name, source, kind))
    return result
