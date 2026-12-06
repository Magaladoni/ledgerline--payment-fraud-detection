"""Start a temporary loopback server and verify its HTTP and Streamlit session responses."""
import asyncio
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import ProxyHandler, build_opener

from scripts.run import ROOT,local_environment


async def read_overview(port):
    from tornado.websocket import websocket_connect
    from streamlit.proto.BackMsg_pb2 import BackMsg
    from streamlit.proto.ForwardMsg_pb2 import ForwardMsg

    ws=await websocket_connect(f"ws://127.0.0.1:{port}/_stcore/stream",subprotocols=["streamlit"],connect_timeout=8)
    async def render(page_hash=""):
        request=BackMsg()
        request.rerun_script.page_script_hash=page_hash
        await ws.write_message(request.SerializeToString(),binary=True)
        titles=[]
        pages={}
        links=0
        while True:
            payload=await asyncio.wait_for(ws.read_message(),timeout=30)
            if payload is None:
                raise RuntimeError("Stream closed before the page finished")
            msg=ForwardMsg.FromString(payload)
            if msg.HasField("navigation"):
                pages={p.page_name:p.page_script_hash for p in msg.navigation.app_pages}
            if msg.HasField("delta") and msg.delta.HasField("new_element"):
                element=msg.delta.new_element
                if element.HasField("exception"):
                    raise RuntimeError(element.exception.message)
                if element.HasField("heading"):
                    titles.append(element.heading.body)
                if element.HasField("page_link"):
                    links+=1
            if msg.HasField("script_finished"):
                break
        return titles,links,pages
    try:
        titles,links,pages=await render()
        if "Executive overview" not in titles or links!=12 or len(pages)!=12:
            raise RuntimeError(f"Unexpected page headings or navigation: {titles}, {links} links")
        for name,page_hash in pages.items():
            if name=="Executive overview":
                continue
            titles,links,_=await render(page_hash)
            expected={"Investigations":"Investigation centre"}.get(name,name)
            if expected not in titles or links!=12:
                raise RuntimeError(f"Failed navigation to {name}: {titles}")
        print("WebSocket rendered all 12 pages through their registered navigation targets.")
    finally:
        ws.close()


def main():
    local_environment()
    import psutil
    with socket.socket() as probe:
        probe.bind(("127.0.0.1",0))
        port=probe.getsockname()[1]
    opener=build_opener(ProxyHandler({}))
    with tempfile.TemporaryDirectory(dir=ROOT/".work") as directory:
        scratch=Path(directory)
        env=dict(os.environ,PAYMENT_TEST_DB=str(scratch/"test.sqlite3"),PAYMENT_TEST_LOGS=str(scratch/"logs"))
        args=[sys.executable,"-m","streamlit","run","app.py","--server.address=127.0.0.1",f"--server.port={port}","--server.headless=true"]
        with (scratch/"server.log").open("w") as log:
            proc=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                for _ in range(30):
                    if proc.poll() is not None:
                        raise RuntimeError("Temporary server exited during startup")
                    try:
                        with opener.open(f"http://127.0.0.1:{port}/_stcore/health",timeout=1) as r:
                            if r.read()==b"ok":
                                break
                    except OSError:
                        time.sleep(.3)
                else:
                    raise RuntimeError("Temporary server did not answer its loopback health check")
                print("HTTP health endpoint returned ok.")
                asyncio.run(read_overview(port))
                tree=[psutil.Process(proc.pid),*psutil.Process(proc.pid).children(recursive=True)]
                rss=sum(p.memory_info().rss for p in tree)/1048576
                print(f"Server process-tree RSS after navigation: {rss:.1f} MiB. Host RAM: {psutil.virtual_memory().percent:.1f}%.")
            finally:
                if proc.poll() is None:
                    children=psutil.Process(proc.pid).children(recursive=True)
                    for child in reversed(children):
                        try:
                            child.terminate()
                        except psutil.NoSuchProcess:
                            pass
                    proc.terminate()
                    proc.wait(timeout=8)
                    psutil.wait_procs(children,timeout=3)


if __name__=="__main__":
    main()

