"""A CPU reference for choosing B's extra prefill cuts under the inbox mutex.

An epoch is an opaque identity for one owner, grant, inbox and A/B pair.
The trusted issuer must forbid any new foreground grant in a sealed epoch.
No authority, receipt, or closure proof can be minted from timing evidence.
"""

FINE = (42,)
FOUR = (81, 42, 120)


class Window:
    def __init__(self, epoch, *, single_sender=False):
        self.epoch = epoch
        self.eligible = single_sender is True and epoch is not None
        self.receipt = None
        self.acked = self.joined = self.opened = False

    def note(self, epoch, event, receipt):
        # Observe actual host transitions. Never consume, admit or deny work.
        if self.opened:
            raise ValueError("stale decision, stop this experiment")
        if epoch is not self.epoch or receipt is None:
            self.eligible = False
        elif event == "accepted" and self.receipt is None:
            self.receipt = receipt
        elif receipt is self.receipt and event == "served_by_a" and not self.acked:
            self.acked = True
        elif receipt is self.receipt and event == "sender_joined" and not self.joined:
            self.joined = True
        else:
            # Includes cancellation, failed delivery, duplicate, another
            # sender, grant turnover and an unrecognized notification.
            self.eligible = False

    def open_b(self, epoch, *, sealed_until_b_returns=False):
        # Only the issuer holding the lane and inbox lock can attest this.
        # Sealing concerns foreground issuance only. B still needs approval.
        if self.opened:
            raise ValueError("reused decision")
        self.opened = True
        if epoch is not self.epoch or epoch is None:
            raise ValueError("unrelated epoch")
        if self.eligible and self.acked and self.joined and sealed_until_b_returns is True:
            return FINE
        return FOUR
