#!/usr/bin/env python3
"""Exact clock calibration shared with the qualified 12f Q4TRACE observer.

Clock model: one affine, constant-frequency device wall clock over the bracketed
capture. Every pre/post round trip constrains both rate and offset. The nominal
HIP rate is only an admission interval (+/-5000 ppm), never the point estimate.
Only interiors valid for EVERY feasible clock mapping enter overlap evidence.
"""
import argparse
from collections import defaultdict
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path


def require(test, message):
    if not test:
        raise ValueError(message)


def clip(poly, a, b, limit):
    """Exact rational polygon clipping in (ns/tick, host offset) coordinates."""
    result = []
    for p, q in zip(poly, poly[1:] + poly[:1]):
        vp, vq = a*p[0] + b*p[1] - limit, a*q[0] + b*q[1] - limit
        if vp <= 0:
            result.append(p)
        if (vp < 0 < vq) or (vq < 0 < vp):
            t = vp / (vp - vq)
            result.append((p[0] + t*(q[0]-p[0]), p[1] + t*(q[1]-p[1])))
    return list(dict.fromkeys(result))


class Clock:
    def __init__(self, brackets, nominal_khz, resolution_ns):
        require(nominal_khz > 0 and resolution_ns > 0, 'clock metadata')
        require(len(brackets) == 64, 'need 32 pre and 32 post brackets')
        brackets = sorted(brackets, key=lambda x: (x['side'], x['ordinal']))
        require([(b['side'], b['ordinal']) for b in brackets] ==
                [(s, i) for s in (0, 1) for i in range(1, 33)], 'calibration ordinals')
        require(all(0 <= b['before'] <= b['after'] and b['after']-b['before'] <= 200000000
                    for b in brackets), 'invalid round trip')
        require(all(b['tick'] < c['tick'] and b['after'] < c['before']
                    for b, c in zip(brackets, brackets[1:])), 'nonmonotonic calibration')
        self.tick0 = brackets[0]['tick']
        self.host0 = brackets[0]['before']
        self.lo_tick, self.hi_tick = self.tick0, brackets[-1]['tick']
        nominal = F(1000000, nominal_khz)
        self.margin = 2*nominal + resolution_ns
        a0, a1 = nominal*F(995, 1000), nominal*F(1005, 1000)
        b0, b1 = -self.margin, brackets[0]['after']-self.host0+self.margin
        poly = [(a0,b0),(a1,b0),(a1,b1),(a0,b1)]
        for b in brackets:
            x = b['tick']-self.tick0
            poly = clip(poly, F(x), F(1), F(b['after']-self.host0)+self.margin)
            poly = clip(poly, F(-x), F(-1), F(self.host0-b['before'])+self.margin)
            require(poly, 'clock rate/offset inconsistent with round-trip evidence')
        self.poly = poly
        self.rate = min(p[0] for p in poly), max(p[0] for p in poly)
        self.report = {
            'model': 'affine constant-frequency wall clock, interpolation only',
            'nominal_khz': nominal_khz, 'ns_per_tick_bounds': list(map(float, self.rate)),
            'nominal_deviation_ppm_bounds': [float((v/nominal-1)*1000000) for v in self.rate],
            'round_trip_ns_min': min(b['after']-b['before'] for b in brackets),
            'round_trip_ns_max': max(b['after']-b['before'] for b in brackets),
            'quantization_and_host_resolution_margin_ns': float(self.margin),
            'bracket_span_ns': brackets[-1]['after']-brackets[0]['before'],
            'pre_samples': 32, 'post_samples': 32, 'feasible_vertices': len(poly),
        }

    def bounds(self, tick):
        require(self.lo_tick <= tick <= self.hi_tick, 'clock extrapolation refused')
        values = [self.host0 + a*(tick-self.tick0) + b for a,b in self.poly]
        return min(values), max(values)

    def duration(self, first, last):
        require(last >= first, 'negative device duration')
        return [float((last-first)*a/1000000) for a in self.rate]
