def reserve_prefix(plan, count, page):
    # The first 2*pages int64 slots of 'address' are writable by each shared block.
    # These blocks execute serially, so preserve the largest possible footprint.
    if plan.step_reads is None or plan.indices.element_size()!=8:
        return None
    reserved=max((2*(reader.plan.end-reader.plan.begin) for reader in plan.step_reads),default=0)
    needed=plan.indices.numel()//page + len(plan.rows)+1
    if reserved+needed>count:
        return None
    return reserved,needed
