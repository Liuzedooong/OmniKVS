"""A scoped, read-only Triton cache for the certified H200 private branch."""
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

import triton
from triton.runtime.cache import FileCacheManager


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def configuration():
    root = Path(os.environ["OSDI_PRIVATE_TRITON_ROOT"])
    manifest = root/"manifest.json"
    if digest(manifest)!=os.environ["OSDI_PRIVATE_TRITON_MANIFEST"]:
        raise RuntimeError("private Triton manifest hash differs")
    signed=json.loads(manifest.read_bytes())
    compiler=Path(triton.__file__).parent
    for name,sealed in signed["compiler"].items():
        if digest(compiler/name)!=sealed:
            raise RuntimeError("mounted Triton compiler differs: "+name)
    return root,signed["groups"]


def private_callsite(frame):
    wanted=None
    while frame is not None:
        module=frame.f_globals.get("__name__")
        name=frame.f_code.co_qualname
        local=frame.f_locals
        if module=="rolling_private" and name=="triton_extend":
            if local.get("options",{}).get("lse_extend") is not None:
                wanted="extend"
        if module=="multi_worker":
            if name=="extend":
                entry=local.get("entry")
                if entry is not None and entry.obj is not None:
                    if wanted=="extend":
                        return "private_extend"
                    if wanted is None:
                        return "private_expand"
                return None
            if name=="decode.<locals>.independent":
                entry=local.get("entry")
                if entry is not None and entry.obj is not None:
                    return "private_block"
            if name=="decode.<locals>.packed" and local.get("k") is not None:
                return "private_packed"
            if name=="decode":
                # A mixed native-head launch can use an ordinary row. Leave
                # those kernels on the stock cache path.
                return None
        frame=frame.f_back
    return None


@lru_cache(maxsize=8)
def verified_children(root, key, names):
    result={}
    for name,sealed in names:
        file=root/"objects"/key/name
        if file.is_symlink() or digest(file)!=sealed:
            raise RuntimeError("private Triton object differs: "+name)
        result[name]=str(file)
    return result


def log(key,event,site,filename):
    row=dict(event=event,key=key,site=site,filename=filename,
             wall_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),pid=os.getpid())
    with open(os.environ["OSDI_PRIVATE_TRITON_LOG"],"a") as sink:
        sink.write(json.dumps(row,separators=(",",":"))+"\n")


class PrivateFileCache(FileCacheManager):
    def __init__(self,key,override=False,dump=False):
        super().__init__(key,override=override,dump=dump)
        self.eligible=not (override or dump)

    def get_group(self,filename):
        result=super().get_group(filename)
        if not self.eligible:
            return result
        root,groups=configuration()
        group=groups.get(self.key)
        if group is None or group["metadata"]!=filename:
            return result
        site=private_callsite(sys._getframe(1))
        mode=os.environ["OSDI_PRIVATE_TRITON_MODE"]
        if result and filename in result:
            log(self.key,"stock_hit",site,filename)
            return result
        if site not in group["allowed_sites"]:
            log(self.key,"ordinary_or_other_scope",site,filename)
            return result
        if mode=="cold":
            log(self.key,"cold_private_lookup",site,filename)
            return result
        if mode!="seeded":
            raise RuntimeError("unknown private Triton treatment")
        files=tuple(sorted(group["sha256"].items()))
        sealed=verified_children(root,self.key,files)
        log(self.key,"private_seed_hit",site,filename)
        return sealed
