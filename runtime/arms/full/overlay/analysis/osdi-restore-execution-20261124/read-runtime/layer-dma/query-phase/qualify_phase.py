"""Three short services at the natural c4b7a-25 shape, with common pressure."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys

import adapter as phase


HERE = Path(__file__).resolve().parent
SERVICE = HERE.parent/'service'
sys.modules['adapter'] = phase.transport
try:
    service = phase.load(SERVICE/'qualify_service.py','phase_service_fixture')
finally:
    sys.modules['adapter'] = phase
qualify = service.qualify
base = qualify.base
HEAD,ENDPOINT,HOST = 96256,108544,12288
CAP = 393216
MODES = {'fixed-double':(0,0,30791),'retire-double':(1,0,30792),'retire-full':(1,1,30793)}
SOURCE = {
    'target':'c4b7aa0785b3c1b60bcabe0baf5d8df2-25',
    'peer':'d220c10c64997b82e23fc128bad3db02-46',
    'short_peer':'44ed8bcdf2d995db73926fe3aa076b46-152',
}


def fixture():
    spec,_ = service.natural.load(service.NATURAL/'contract.json')
    nodes = {n['key']:n for root in spec['roots'].values() for n in root['nodes'] if n['kind']=='target'}
    data = {}
    for role,key in SOURCE.items():
        archived = gzip.decompress((service.NATURAL/'wire'/(key+'.json.gz')).read_bytes())
        body,node = json.loads(archived),nodes[key]
        if (base.sha(archived)!=node['payload_sha256'] or base.token_sha(body['input_ids'])!=node['input_ids_sha256']
                or body['rid']!=node['rid'] or len(body['input_ids'])!=node['input_tokens']):
            raise ValueError('wrong original wire '+key)
        data[role] = body,node['payload_sha256']

    result = {}
    for key,role,end,limit in (
        ('middle','target',HEAD+1,1),('donor','target',ENDPOINT+1,1),
        ('prime_peer','peer',136193,1),('prime_short_peer','short_peer',155649,1),
        ('peer','peer',None,900),('short_peer','short_peer',None,None),('target','target',None,None),
    ):
        raw,sha = data[role]
        body = raw|{'sampling_params':dict(raw['sampling_params'])}
        if end is not None:
            body['input_ids'] = body['input_ids'][:end]
            body['rid'] = 'rev18-target-phase-prime-'+key
        if limit is not None:
            body['sampling_params']['max_new_tokens'] = limit
        result[key] = dict(key=key,root='query-phase-qualification',turn=key,rid=body['rid'],
                           input_tokens=len(body['input_ids']),output=body['sampling_params']['max_new_tokens'],
                           input_ids_sha256=base.token_sha(body['input_ids']),
                           payload_sha256=base.sha(base.canonical(body)),original_payload_sha256=sha,payload=body)
    return result


def arm_for(cap,target):
    if cap!=CAP or target!=fixture()['target']['rid']:
        raise ValueError('phase fixture drift')
    arm = phase.create_arm(service.natural,service.host,base)
    prepare,install = arm.prepare,arm.install

    def prepared(out,manifest,direct,port):
        name = prepare(out,manifest,direct,port)
        server,profile_path = out/'server.sh',out/'resident-profile.json'
        shell = server.read_text()
        # Apply the same qualification-only effective-source digest to all arms.
        shell = phase.transport.once(shell,'export OSDI_LAYER_DMA_AUDIT_FRAMES=0\nexport OSDI_LAYER_DMA_WARM=0\n',
                                     'export OSDI_LAYER_DMA_AUDIT_FRAMES=1\nexport OSDI_LAYER_DMA_WARM=1\n')
        server.write_text(shell)
        service.prepare_fixture(arm,out,manifest,name,target,target,prewarm=False)
        profile = json.loads(profile_path.read_bytes())
        profile['layer_dma']['source_audit'] = True
        profile['layer_dma']['qualification_observers'] = True
        profile['startup_dma_prewarm'] = True
        entry = profile['source_sha256']['dma_fixture_evict']
        path = out/'launch-sources/layer-dma/fixture_evict.py'
        old = base.sha(path.read_bytes())
        source = phase.transport.once(path.read_text(),'HOST = 29184',f'HOST = {HOST}')
        compile(source,str(path),'exec')
        path.write_text(source)
        entry['overlay_sha256'] = new = base.sha(path.read_bytes())
        server.write_text(server.read_text().replace(old,new))
        base.write(profile_path,profile)
        return name

    def installed(name):
        install(name)
        ready = base.ready

        def verified(out,container,port,uuid):
            ready(out,container,port,uuid)
            arm.verify_physical_budget(out)

        base.ready = verified

    arm.prepare,arm.install = prepared,installed
    return arm


def main():
    parser = argparse.ArgumentParser(description=__doc__,add_help=False)
    parser.add_argument('--phase',required=True,choices=MODES)
    options,remaining = parser.parse_known_args()
    shrink,full,port = MODES[options.phase]
    os.environ['OSDI_GG_RETIRE_PREFILL_OUTPUT'] = str(shrink)
    os.environ['OSDI_GG_KEEP_FULL_COMPRESSED'] = str(full)
    service.HEAD,service.ENDPOINT,service.HOST = HEAD,ENDPOINT,HOST
    rows = fixture()
    qualify.HERE,qualify.TARGET,qualify.CAP,qualify.PORT = HERE,rows['target']['rid'],CAP,port
    qualify.Qualification,qualify.fixture,qualify.replay = arm_for,lambda:rows,service.replay
    sys.argv = [sys.argv[0],*remaining]
    qualify.main()


if __name__=='__main__':
    main()
