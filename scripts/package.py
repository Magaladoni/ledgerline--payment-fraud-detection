"""Build a source-only ZIP with an explicit inventory."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]


def main():
    files=[p for p in ROOT.iterdir() if p.is_file() and (p.suffix in {".py",".md",".txt",".yml"} or p.name in {"Dockerfile",".gitignore",".dockerignore"})]
    for folder in ["src","views","scripts","notebooks","docs","tests",".streamlit"]:
        files.extend(p for p in (ROOT/folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix in {".py",".ps1",".sql",".ipynb",".md",".pdf",".toml",".png"})
    files.append(ROOT/"data/example.csv")
    dest=ROOT/"outputs/ledgerline-project.zip"
    dest.parent.mkdir(exist_ok=True)
    with ZipFile(dest,"w",ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path,path.relative_to(ROOT))
    with ZipFile(dest) as archive:
        assert archive.testzip() is None
        print(len(archive.namelist()),"files packaged in",dest)


if __name__=="__main__":
    main()

