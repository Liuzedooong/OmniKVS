"""Fail closed if the isolated benchmark client cannot install its hooks."""
import os
import sys
if os.getenv('OSDI_CONTROL'):
    try:
        import client_runtime
    except BaseException as exc:
        sys.stderr.write('FATAL: OSDI client instrumentation failed: '+repr(exc)+'\n')
        sys.stderr.flush()
        os._exit(78)
