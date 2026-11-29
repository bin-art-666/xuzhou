"""徐州市小麦六步实验的统一入口。"""
from pathlib import Path

from src.pipeline import run


def main():
    run(Path(__file__).resolve().parent)


if __name__ == "__main__":
    main()
