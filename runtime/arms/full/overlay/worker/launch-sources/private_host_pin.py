"""Transfer a prepared rolling read from upload credit to a held Host pin."""


class RollingHostPin:
    def __init__(self, ticket):
        self.anchor = ticket.anchor
        self.pin = ticket.pin

    def release(self, tree):
        if self.pin is None:
            return False
        tree.dec_host_lock_ref(self.anchor, self.pin)
        self.pin = None
        return True


def retire_staged_credit(restore, ticket, prepared):
    """Call after state scatter completes, on the scheduler thread."""
    charge = ticket.bytes
    native_tickets = (*restore.active.values(),
                      *(item for _, _, tickets, _ in restore.inflight for item in tickets))
    if (type(charge) is not int or not 0 < charge <= restore.used
            or ticket.pin is None or ticket.key in restore.pending
            or any(item is ticket or item.key == ticket.key for item in native_tickets)
            or not ticket.future.done() or ticket.future.result() is not prepared
            or not prepared.plan.started or prepared.plan.done
            or prepared.guard.bytes != 0 or prepared.guard.released or prepared.guard.finalized):
        raise RuntimeError("rolling source has no exclusively owned upload credit to retire")
    pin = RollingHostPin(ticket)
    before = restore.used
    restore.used = before - charge
    ticket.bytes = 0
    return pin, dict(ordinary_upload_credit_bytes=charge, ordinary_credit_before_bytes=before,
                     ordinary_credit_after_bytes=restore.used, oversized=ticket.osdi_oversized)
