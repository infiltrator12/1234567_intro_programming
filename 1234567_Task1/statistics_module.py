import math
from statistics import mean, median, mode, variance, stdev
from typing import List, Optional

class StatisticsError(Exception):
    pass

class Statistics:
    @staticmethod
    def safe_mean(values: List[float]) ->  Optional[float]:
        vals = [v for v in values if v is not None]
        if not vals:
            return None
        return mean(vals)

    @staticmethod
    def safe_median(values: List[float]) -> Optional[float]:
        vals = [v for v in values if v is not None]
        if not vals:
            return None
        return median(vals)

    @staticmethod
    def safe_mode(values: List[float]) -> Optional[float]:
        vals = [v for v in values if v is not None]
        if not vals:
            return None
        try:
            return mode(vals)

        #No unique mode
        except Exception:
            return None

    @staticmethod
    def safe_variance(values: List[float]) -> Optional[float]:
        vals = [v for v in values if v is not None]
        if len(vals) < 2:
            return None
        return variance(vals)

    @staticmethod
    def safe_stdev(values: List[float]) -> Optional[float]:
        vals = [v for v in values if v is not None]
        if len(vals) < 2:
            return None
        return stdev(vals)

    @staticmethod
    def safe_min(values: List[float]) -> Optional[float]:
        vals = [v for v in values if v is not None]
        return min(vals) if vals else None

    @staticmethod
    def safe_max(values: List[float]) -> Optional[float]:
        vals = [v for v in values if not None]
        return max(vals) if vals else None

