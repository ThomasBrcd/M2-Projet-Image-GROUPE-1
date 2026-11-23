"""Lancement graphique : python app.py. CLI : python app.py --help."""
import sys
import os
from pathlib import Path

# --- REDIRECTION TRANSPARENTE VERS .venv_5070 SI GPU RTX 50-SERIES (BLACKWELL) DÉTECTÉ ---
_root = Path(__file__).resolve().parent
_venv_5070 = _root / ".venv_5070" / "Scripts" / "python.exe"
if _venv_5070.is_file() and Path(sys.executable).resolve() != _venv_5070.resolve():
    try:
        import torch
        if torch.cuda.is_available():
            _cap = torch.cuda.get_device_capability(0)
            _archs = torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else []
            if _cap[0] >= 12 and f"sm_{_cap[0]}{_cap[1]}" not in _archs:
                print(f"[FaceAnon] GPU {_cap} détecté sur l'environnement non compatible {Path(sys.executable).parent.parent.name}.")
                print(f"[FaceAnon] Redirection automatique vers l'environnement compatible .venv_5070...")
                import subprocess
                _script = str(Path(__file__).resolve())
                _cmd = [str(_venv_5070), _script] + sys.argv[1:]
                _res = subprocess.run(_cmd)
                sys.exit(_res.returncode)
    except Exception:
        pass

# --- AJOUT POUR PARTAGER CUDA AVEC ONNX RUNTIME ---
import torch
torch_lib_path = os.path.join(os.path.dirname(torch.__file__), "lib")
os.environ["PATH"] = torch_lib_path + os.pathsep + os.environ.get("PATH", "")
if hasattr(os, 'add_dll_directory'):
    os.add_dll_directory(torch_lib_path)


def main():
    root = Path(__file__).resolve().parent
    for variable, folder in (("TORCH_HOME", "torch"), ("TORCH_EXTENSIONS_DIR", "torch_extensions"),
                             ("DNNLIB_CACHE_DIR", "dnnlib"), ("MPLCONFIGDIR", "matplotlib")):
        os.environ.setdefault(variable, str(root / ".cache" / folder))
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) > 1:
        from src.cli import main as cli_main
        return cli_main()
    try:
        from PySide6.QtWidgets import QApplication
        from src.gui.main_window import MainWindow
    except ImportError as exc:
        print(f"Dépendance manquante : {exc}. Installer requirements.txt avec Python 3.10 x64.", file=sys.stderr)
        return 2
    app = QApplication(sys.argv)
    app.setApplicationName("FaceAnon")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
