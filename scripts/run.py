"""Launch the dashboard using only project-owned runtime paths."""
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]


def local_environment():
    paths={"TEMP":"tmp","TMP":"tmp","TMPDIR":"tmp","USERPROFILE":"home","XDG_CACHE_HOME":"cache",
           "MPLCONFIGDIR":"mpl","NUMBA_CACHE_DIR":"cache"}
    for key,folder in paths.items():
        path=ROOT/".work"/folder
        path.mkdir(parents=True,exist_ok=True)
        os.environ[key]=str(path)
    os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                      STREAMLIT_BROWSER_GATHER_USAGE_STATS="false")
    os.chdir(ROOT)


if __name__=="__main__":
    local_environment()
    from streamlit.web import cli
    sys.argv=["streamlit","run","app.py","--server.address=127.0.0.1","--server.port=8501","--server.headless=true"]
    sys.exit(cli.main())

