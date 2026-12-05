"""Use the session's working SSH443/LFS route for one publication process."""
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
env=os.environ.copy()
for key in ['HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']:
    value=env.get(key,'')
    if '127.0.0.1:7897' in value or 'localhost:7897' in value:env.pop(key,None)
env.update(GIT_LFS_SKIP_SMUDGE='1',GIT_TERMINAL_PROMPT='0',
    GIT_SSH_COMMAND='ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o HostKeyAlias=github.com -o Hostname=ssh.github.com -o ConnectTimeout=8 -p 443')
entries=[('url.ssh://git@ssh.github.com:443/.insteadOf','https://github.com/'),
         ('http.proxy',''),
         ('lfs.https://github.com/Liuzedooong/OmniKVS.git/info/lfs.locksverify','false')]
count=int(env.get('GIT_CONFIG_COUNT','0'))
for i,(key,value) in enumerate(entries,start=count):
    env['GIT_CONFIG_KEY_'+str(i)]=key;env['GIT_CONFIG_VALUE_'+str(i)]=value
env['GIT_CONFIG_COUNT']=str(count+len(entries))
assert sys.argv[1]=='publish_four_arm_report.py'
raise SystemExit(subprocess.run([sys.executable,'-u',str(HERE/sys.argv[1]),*sys.argv[2:]],env=env).returncode)
