# -*- coding: utf-8 -*-
"""exe を、使っている画面に出さずに操作して確かめる。見えない別のデスクトップの中で開く。

使い方: .venv\\Scripts\\python.exe -I -X utf8 tools\\try_exe.py <exe> <結果を置くフォルダー>
検出してから、ショートカット・シンボリックリンク・ハードリンクにする流れと、実体化・圧縮を通す。
画面の写し（.png）と、できたファイルの一覧（結果.txt）を残すので、2つの版で見比べられる。
管理者の確認は出さず、ふつうの権限で動かす。エクスプローラーや CSV を開くボタンは、
使っている画面に窓が出るので押さない。
"""
import ctypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from ctypes import wintypes as w
from pathlib import Path

from PIL import Image

u, k, g = ctypes.WinDLL('user32', use_last_error=True), ctypes.WinDLL('kernel32'), ctypes.WinDLL('gdi32')
u.CreateDesktopW.restype = w.HANDLE
u.SetThreadDesktop.argtypes = u.CloseDesktop.argtypes = [w.HANDLE]
u.PostMessageW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
u.SendMessageTimeoutW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM, w.UINT, w.UINT, ctypes.c_void_p]
u.GetWindowDC.restype = g.CreateCompatibleDC.restype = g.CreateCompatibleBitmap.restype = w.HANDLE
u.GetWindowDC.argtypes = g.CreateCompatibleDC.argtypes = g.DeleteDC.argtypes = g.DeleteObject.argtypes = [w.HANDLE]
g.CreateCompatibleBitmap.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_int]
g.SelectObject.argtypes = [w.HANDLE, w.HANDLE]
g.GetDIBits.argtypes = [w.HANDLE, w.HANDLE, w.UINT, w.UINT, ctypes.c_void_p, ctypes.c_void_p, w.UINT]
u.PrintWindow.argtypes = [w.HWND, w.HANDLE, w.UINT]
u.ReleaseDC.argtypes = [w.HWND, w.HANDLE]
EACH = ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
DESKTOP = f'dlt-test-{os.getpid()}'
TITLE = 'Duplicate Link Tool'


def send(window, message: int, a: int, b: int) -> int:
    """相手が処理し終えるまで待つ。5秒で答えなければ止める。"""
    answer = ctypes.c_size_t()
    if not u.SendMessageTimeoutW(window, message, a, b, 0, 5000, ctypes.byref(answer)):
        raise TimeoutError(f'窓が {message:#x} に答えない')
    return answer.value


def text_of(window) -> str:
    buffer = ctypes.create_unicode_buffer(300)
    u.GetWindowTextW(window, buffer, 300)
    return buffer.value


def class_of(window) -> str:
    buffer = ctypes.create_unicode_buffer(100)
    u.GetClassNameW(window, buffer, 100)
    return buffer.value


def rect_of(window):
    r = w.RECT()
    u.GetWindowRect(window, ctypes.byref(r))
    return r.left, r.top, r.right, r.bottom


def area(window) -> int:
    left, top, right, bottom = rect_of(window)
    return (right - left) * (bottom - top)


def children(parent=None) -> list:
    found = []
    each = EACH(lambda window, _: found.append(window) or True)
    if parent is None:
        u.EnumDesktopWindows(u.GetThreadDesktop(k.GetCurrentThreadId()), each, 0)
    else:
        u.EnumChildWindows(parent, each, 0)
    return [window for window in found if u.IsWindowVisible(window)]


def wait(check, seconds: float, what: str):
    end = time.time() + seconds
    while time.time() < end:
        value = check()
        if value:
            return value
        time.sleep(0.1)
    raise TimeoutError(what)


def picture(window) -> Image.Image:
    left, top, right, bottom = rect_of(window)
    width, height = right - left, bottom - top
    dc = u.GetWindowDC(window)
    memory = g.CreateCompatibleDC(dc)
    bitmap = g.CreateCompatibleBitmap(dc, width, height)
    old = g.SelectObject(memory, bitmap)
    u.PrintWindow(window, memory, 2)
    head = (ctypes.c_uint32 * 10)(40, width, 2 ** 32 - height, 1 | 32 << 16)
    pixels = ctypes.create_string_buffer(width * height * 4)
    g.SelectObject(memory, old)
    g.GetDIBits(memory, bitmap, 0, height, pixels, head, 0)
    g.DeleteObject(bitmap)
    g.DeleteDC(memory)
    u.ReleaseDC(window, dc)
    return Image.frombuffer('RGB', (width, height), pixels, 'raw', 'BGRX', 0, 1).copy()


def shot(window, path: Path):
    picture(window).save(path)


class App:
    def __init__(self, exe: Path):
        # exe は管理者での起動を求めるが、試験ではふつうの権限で動かす
        env = {name: os.environ[name] for name in ('SystemRoot', 'TEMP', 'TMP', 'USERPROFILE', 'APPDATA', 'LOCALAPPDATA', 'COMSPEC')}
        system = env['SystemRoot'] + r'\System32'
        env.update(__COMPAT_LAYER='RunAsInvoker', DLTOOL_SKIP_ELEVATION='1',
                   PATH=f'{system};{env["SystemRoot"]};{system}\\WindowsPowerShell\\v1.0')
        self.folder = exe.parent
        began = time.time()
        self.process = popen_on_desktop(exe, env)
        self.window = wait(lambda: next((x for x in children() if text_of(x) == TITLE and class_of(x) == 'TkTopLevel'), None), 40, '窓が出ない')
        self.started = time.time() - began
        time.sleep(3)  # 前面に出す処理とアイコンの設定が、窓の出た 1 秒後まで続く
        self.mark = bool(send(self.window, 0x129, 0, 0) & 4)
        self.settle()
        self.thread = u.GetWindowThreadProcessId(self.window, None)

    def settle(self):
        """送った操作を相手が全部受け取るまで待つ。無害な状態の印を後ろに並べ、変わるのを見る。"""
        self.mark = not self.mark
        u.PostMessageW(self.window, 0x128, 4 << 16 | (1 if self.mark else 2), 0)
        wait(lambda: bool(send(self.window, 0x129, 0, 0) & 4) == self.mark, 20, '操作を受け取らない')
        time.sleep(0.15)

    def widgets(self) -> list:
        return [(x, rect_of(x)) for x in children(self.window)]

    def look(self, window) -> bytes:
        """部品の今の見た目。"""
        left, top, right, bottom = rect_of(window)
        x, y = rect_of(self.window)[:2]
        return picture(self.window).crop((left - x, top - y, right - x, bottom - y)).tobytes()

    def click(self, window, x: int = 0, y: int = 0, until=None, patience: float = 4):
        """押して、効いたことを確かめる。until が無ければ、部品の見た目が変わったことで見る。

        外から送るボタンの状態は、相手の側で本物のマウスの状態に戻されることがあり、
        20回に1回ほど伝わらない（どの版の exe でも同じ）。効いていなければ押し直す。
        """
        before = self.look(window)
        until = until or (lambda: self.look(window) != before)
        for _ in range(6):
            self.press(window, x, y)
            try:
                return wait(until, patience, '')
            except TimeoutError:
                continue
        raise TimeoutError('押しても変わらない')

    def press(self, window, x: int, y: int):
        left, top, right, bottom = rect_of(window)
        x, y = x or (right - left) // 2, y or (bottom - top) // 2
        place = y << 16 | x
        keys = (ctypes.c_ubyte * 256)()
        u.AttachThreadInput(k.GetCurrentThreadId(), self.thread, True)
        # 相手が処理し終えるまで戻らない送り方にし、押す・離すの状態を取り違えさせない
        send(window, 0x200, 0, place)
        keys[1] = 0x80
        u.SetKeyboardState(keys)
        send(window, 0x201, 1, place)
        keys[1] = 0
        u.SetKeyboardState(keys)
        send(window, 0x202, 0, place)
        u.AttachThreadInput(k.GetCurrentThreadId(), self.thread, False)
        self.settle()

    def type(self, window, text: str):
        self.click(window)
        for letter in text:
            u.PostMessageW(window, 0x102, ord(letter), 1)
        self.settle()

    def rows(self) -> list:
        """入れ子の一番内側の部品を、上から下、左から右に並べる。"""
        rects = self.widgets()
        inner = [(x, r) for x, r in rects if not children(x)]
        lines = {}
        for x, r in inner:
            middle = (r[1] + r[3]) // 2
            line = next((m for m in lines if abs(m - middle) < 8), middle)
            lines.setdefault(line, []).append((r[0], x))
        return [[x for _, x in sorted(lines[m])] for m in sorted(lines)]

    def log(self) -> str:
        return ''.join(p.read_text('utf-8') for p in self.folder.glob('link_tool_log_*.txt'))

    def close(self) -> int:
        u.PostMessageW(self.window, 0x10, 0, 0)
        try:
            return self.process.wait(20)
        except subprocess.TimeoutExpired:
            subprocess.run(['taskkill', '/T', '/F', '/PID', str(self.process.pid)], capture_output=True, creationflags=0x08000000)
            return -1


def popen_on_desktop(exe: Path, env: dict):
    """別のデスクトップを指定して起動する。Popen の STARTUPINFO は lpDesktop を渡さないので、直接呼ぶ。"""
    class Startup(ctypes.Structure):
        _fields_ = [('cb', w.DWORD), ('r', w.LPWSTR), ('desktop', w.LPWSTR), ('title', w.LPWSTR), ('n', w.DWORD * 8),
                    ('show', w.WORD), ('cb2', w.WORD), ('p', ctypes.c_void_p), ('h', w.HANDLE * 3)]

    class Info(ctypes.Structure):
        _fields_ = [('process', w.HANDLE), ('thread', w.HANDLE), ('pid', w.DWORD), ('tid', w.DWORD)]

    start, info = Startup(desktop=DESKTOP), Info()
    start.cb = ctypes.sizeof(start)
    block = ctypes.create_unicode_buffer('\0'.join(f'{a}={b}' for a, b in sorted(env.items())) + '\0\0')
    if not k.CreateProcessW(str(exe), None, None, None, False, 0x400, block, str(exe.parent), ctypes.byref(start), ctypes.byref(info)):
        raise ctypes.WinError()

    class Process:
        pid = info.pid

        @staticmethod
        def wait(seconds):
            if k.WaitForSingleObject(w.HANDLE(info.process), int(seconds * 1000)):
                raise subprocess.TimeoutExpired(str(exe), seconds)
            code = w.DWORD()
            k.GetExitCodeProcess(w.HANDLE(info.process), ctypes.byref(code))
            return code.value
    return Process


def make_files(root: Path):
    for name, body in {'a/same.txt': 'x' * 5000, 'a/日本語.txt': 'y' * 300, 'a/only_a.txt': 'aa', 'a/sub/deep.bin': 'z' * 70000,
                       'b/same.txt': 'x' * 5000, 'b/別の名前.txt': 'y' * 300, 'b/only_b.txt': 'bbb', 'b/deep_copy.bin': 'z' * 70000}.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, 'utf-8')


def listing(root: Path) -> list:
    lines = []
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            lines.append(f'{path.relative_to(root)} シンボリックリンク -> {os.readlink(path)}')
        elif path.is_file():
            kind = 'ショートカット' if path.suffix == '.lnk' else f'{path.stat().st_size} バイト'
            lines.append(f'{path.relative_to(root)} {kind} 名前の数 {path.stat().st_nlink}')
    return lines


def scenario(exe: Path, out: Path, number: int, kind: str) -> list:
    folder = out / 'work' / str(number)
    folder.mkdir(parents=True)
    copy = folder / 'DuplicateLinkTool.exe'
    shutil.copyfile(exe, copy)
    files = folder / 'files'
    make_files(files)
    app, said = App(copy), [f'== {kind}']
    try:
        shot(app.window, out / f'{number}-1起動.png')
        rows = app.rows()
        entries = [row[0] for row in rows if len(row) in (2, 3) and rect_of(row[0])[2] - rect_of(row[0])[0] > 500][:3]
        for entry, path in zip(entries, (files / 'a', files / 'b', files / 'b')):
            app.type(entry, str(path))
        buttons = max(rows, key=len)
        labels = {}
        for x in buttons:  # 色付きの丸と文字は別の部品なので、親の枠ごとに1つのボタンと数える
            parent = u.GetParent(x)
            labels.setdefault(parent if len(children(parent)) < 5 else x, x)
        detect, link, cancel, open_a, open_b, real, pack, csv = labels.values()
        kinds = next(row for row in rows if len(row) == 3 and row[0] not in entries)
        if number:  # ショートカットは最初から選ばれている
            app.click(kinds[number], 10)
        app.click(detect, until=lambda: '重複検出を開始しました' in app.log())
        wait(lambda: '重複検出: 重複' in app.log(), 20, '検出が終わらない')
        time.sleep(0.7)
        shot(app.window, out / f'{number}-2検出.png')
        tree = max((x for x, _ in app.widgets() if not children(x)), key=area)
        app.click(tree, 30, 14)  # 見出しの四角で全部を選ぶ。ほかの列を押すとエクスプローラーが開く
        app.click(link, until=lambda: 'リンク化処理開始' in app.log())
        wait(lambda: 'リンク化処理完了' in app.log(), 40, 'リンク化が終わらない')
        time.sleep(1)
        shot(app.window, out / f'{number}-3リンク化.png')
        said += listing(files)
        dialog = app.click(pack, until=lambda: next((x for x in children() if class_of(x) == '#32770'), None), patience=25)
        for _ in range(10):  # 窓の中身がそろう前の「保存」は効かないので、閉じるまで送り直す
            time.sleep(1.5)
            if not u.IsWindow(dialog):
                break
            u.PostMessageW(dialog, 0x111, 1, 0)
        done = wait(lambda: next((x for x in children() if text_of(x) in ('完了', 'エラー')), None), 40, '圧縮が終わらない')
        said.append('圧縮: ' + text_of(done))
        u.PostMessageW(done, 0x10, 0, 0)
        time.sleep(0.7)
        for archive in files.glob('*.zip'):
            with zipfile.ZipFile(archive) as z:
                said += [f'  {i.filename} {i.file_size} {i.CRC:08x}' for i in sorted(z.infolist(), key=lambda i: i.filename)]
            archive.unlink()
        app.click(real, until=lambda: 'リンク実体化を開始' in app.log())
        wait(lambda: re.search(r'実体化.*(完了|終了)', app.log().split('リンク実体化を開始')[-1]) and 'リンク実体化を開始' in app.log(), 40, '実体化が終わらない')
        time.sleep(1)
        for window in children():
            if class_of(window) == '#32770':
                said.append('窓: ' + text_of(window))
                u.PostMessageW(window, 0x10, 0, 0)
        time.sleep(0.5)
        shot(app.window, out / f'{number}-4実体化.png')
        said += listing(files)
    except Exception as error:
        shot(app.window, out / f'{number}-失敗.png')
        said.append(f'不合格: {error!r} 窓: {[text_of(x) for x in children()]}')
    said.append(f'終了の番号 {app.close()}')
    said += [re.sub(r'^\[[\d:]+\] ', '', line).replace(str(folder), '<場所>') for line in app.log().splitlines()]
    report = folder / 'duplicate_report.csv'
    said += report.read_text('utf-8').replace(str(folder), '<場所>').splitlines() if report.exists() else ['CSV が無い']
    print(f'{kind}: 窓が出るまで {app.started:.1f} 秒', flush=True)
    return said


def main():
    exe, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    kinds = ('ショートカット', 'シンボリックリンク', 'ハードリンク')
    if len(sys.argv) < 4:  # 3つの流れは互いに関係しないので、別のデスクトップで同時に動かす
        runs = [subprocess.Popen([sys.executable, '-I', '-X', 'utf8', __file__, str(exe), str(out), str(n)]) for n in range(len(kinds))]
        return max(run.wait() for run in runs)
    number = int(sys.argv[3])
    desktop = u.CreateDesktopW(DESKTOP, None, None, 0, 0x10000000, None)
    if not desktop:
        raise ctypes.WinError(ctypes.get_last_error())
    said = []

    def run():
        u.SetThreadDesktop(desktop)
        said.extend(scenario(exe, out, number, kinds[number]))

    u.SetProcessDPIAware()
    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    u.CloseDesktop(desktop)
    (out / f'{number}-結果.txt').write_text('\n'.join(said), 'utf-8')
    failed = [line for line in said if line.startswith('不合格')]
    print('\n'.join(failed) or f'{kinds[number]}: 最後まで通った')
    return int(bool(failed))


if __name__ == '__main__':
    sys.exit(main())
