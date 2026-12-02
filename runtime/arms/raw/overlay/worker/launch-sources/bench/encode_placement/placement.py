"""Static component-placement probes; no runtime mode mutation.

The admission reservation, DMA representation, and seal operation use the
same decision. Every complete hybrid endpoint still publishes atomically.
"""
import os

POLICIES = ('default', 'cpu_temporal', 'cpu_kv')
POLICY = os.environ.get('REV15_ENCODE_PLACEMENT', 'default')


def gpu_encode(mode, code, policy=None):
    policy = POLICY if policy is None else policy
    if policy not in POLICIES:
        raise ValueError('unsupported encode placement')
    if mode not in ('GG', 'CG', 'CC'):
        raise ValueError('placement requires compressed mode')
    if code not in (0, 1, 2):
        raise ValueError('unsupported component code')
    if policy != 'default' and mode != 'GG':
        raise ValueError('partial placement requires GG recovery')
    if not code or mode != 'GG':
        return False
    return not ((policy == 'cpu_temporal' and code == 2) or
                (policy == 'cpu_kv' and code == 1))
