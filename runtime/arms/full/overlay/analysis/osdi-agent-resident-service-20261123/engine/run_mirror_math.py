"""Numerical qualification of the mixed native/packed FA3 row on the isolated H200."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import subprocess
import sys

here=Path(__file__).resolve().parent
project=here.parents[2]
out=here/sys.argv[1]
site=json.loads((project/"bench/site.json").read_bytes())
with (project/"rev12/gpu1.lock").open("a+") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    usage=subprocess.check_output(["nvidia-smi","-i","1","--query-gpu=uuid,memory.used","--format=csv,noheader,nounits"],text=True)
    gpu,used=usage.strip().split(", ")
    assert gpu=="GPU-a382d5a8-c844-171f-bf8d-726156d6661a" and int(used)<200
    out.mkdir()
    work="/work/"+str(here.relative_to(project))
    argv=["docker","run","--rm","--network=none","--gpus","device=1","--name","osdi-"+out.name,
          "--cpuset-cpus","48-55","--cpuset-mems","1","-v",str(project)+":/work:ro",
          "-v",str(out)+":/qual","-e","PYTHONDONTWRITEBYTECODE=1","-e","OMP_NUM_THREADS=4",
          "-e","TRITON_CACHE_DIR=/qual/triton","-e","XDG_CACHE_HOME=/qual/cache","-e",
          "PYTHONPATH="+":".join([work,"/work/bench","/work/rev15/backend-a3/experimental"]),
          "--entrypoint","/work/env/sglang/bin/python",site["image"],"-Bu",work+"/check_mirror_attention.py"]
    (out/"launch.json").write_text(json.dumps(dict(pid=os.getpid(),command=argv,source_sha256={
        n:hashlib.sha256((here/n).read_bytes()).hexdigest() for n in ("mirror_attention.py","check_mirror_attention.py","resident_fa3.py")
    }),indent=2))
    with (out/"log").open("x") as log:
        subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=100)
    result=json.loads((out/"log").read_text().splitlines()[-1])
    assert result["status"]=="PASS" and len(result["cases"])==10
    (out/"proof.json").write_text(json.dumps(result,indent=2)+"\n")
