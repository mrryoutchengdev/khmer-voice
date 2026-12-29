"""Launch the Khmer Voice Gradio Web UI.

Usage:
    python app.py
    python app.py --host 0.0.0.0 --port 7860 --share
    python app.py --backend mock   # offline UI smoke test without downloading weights
"""

from khmer_voice.ui import _main, build_app, launch_app

__all__ = ["build_app", "launch_app"]

if __name__ == "__main__":
    _main()
