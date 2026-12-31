
class AlertLogic:
    """Alert after k consecutive windows >= threshold, then stay quiet for cooldown_s.
    Use one instance per tracked person."""

    def __init__(self, threshold=0.4, k=2, cooldown_s=10.0):
        self.threshold, self.k, self.cooldown_s = threshold, k, cooldown_s
        self.count = 0
        self.last_alert = None

    def update(self, prob, time_s):
        self.count = self.count + 1 if prob >= self.threshold else 0
        if self.count < self.k:
            return False
        if self.last_alert is not None and time_s - self.last_alert < self.cooldown_s:
            return False
        self.last_alert = time_s
        return True
