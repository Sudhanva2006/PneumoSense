"""PneumoSense command-line entry point."""

from __future__ import annotations

from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parent
    print("PneumoSense")
    print("Run dataset inspection:")
    print("  python src/dataset_inspection.py")
    print("Run feature extraction:")
    print("  python src/extract_features.py")
    print("Launch the dashboard:")
    print("  python -m streamlit run app/app.py")
    print(f"Project root: {project_root}")


if __name__ == "__main__":
    main()