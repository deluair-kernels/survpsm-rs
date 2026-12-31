"""Independent SciPy distribution checks and same-input PSA timings."""
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

def output(*args):
    return subprocess.check_output(args, text=True).strip()

def parity():
    count = 0
    for t in (.01, .7, 1., 3., 10.):
        cases = [
            ('exp', [-1.], stats.expon.sf(t, scale=math.e)),
            ('weibull', [.2, .3], stats.weibull_min.sf(t, np.exp(.3), scale=np.exp(.2))),
            ('gompertz', [-1., .1], stats.gompertz.sf(t, np.exp(-1.)/.1, scale=10)),
            ('lnorm', [.2, .3], stats.lognorm.sf(t, np.exp(.3), scale=np.exp(.2))),
            ('llogis', [.2, .3], stats.fisk.sf(t, np.exp(.3), scale=np.exp(.2))),
        ]
        z = (np.log(t)-.2)/np.exp(.3)
        for q in (-1.2, -.3, -.001, .001, .3, 1.2):
            tail = stats.gamma.sf if q > 0 else stats.gamma.cdf
            cases.append(('gg', [.2, .3, q], tail(np.exp(q*z)/q**2, 1/q**2)))
        for a,b in ((.25, .8), (3., 4.), (10., 2.)):
            cases.append(('gf', [.2, .3, np.log(a), np.log(b)], stats.f.sf(np.exp(z), 2*a, 2*b)))
        for name,p,expected in cases:
            actual = float(output('target/release/survpsm','survival', name, str(t), *map(str,p)))
            math_close(actual,expected)
            count += 1
    return count

def math_close(a,b):
    if not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-13):
        raise ValueError((a,b))

def numpy_psa(z):
    x,y = np.exp(z @ factor.T + [-.8,-1.5]).T
    a = np.exp(-(np.maximum(x,y)+np.log1p(.035))*(1./12))
    b = np.exp(-(y+np.log1p(.035))*(1./12))
    p,o,s = np.ones(len(z)),np.ones(len(z)),np.full(len(z),.41)
    tmp = np.empty_like(p)
    v = np.empty_like(p)
    for j in range(1,241):
        p *= a
        o *= b
        np.subtract(o,p,out=tmp)
        tmp *= .54
        np.multiply(p,.82,out=v)
        tmp += v
        if j==240:
            tmp *= .5
        s += tmp
    return np.cumsum(s*(1./12))[-1]

def record(rows):
    times,values = zip(*rows)
    if len(times)<8 or min(times)<=0 or len(set(values))!=1:
        raise ValueError(rows)
    return dict(seconds=times[1:],median_seconds=statistics.median(times[1:]),sum_qaly=values[0])

def native(path):
    return record([tuple(map(float,line.split())) for line in output(path,'target/draws.bin').splitlines()])

checks=parity()
factor=np.linalg.cholesky([[.16,.06],[.06,.09]])
z=np.random.default_rng(2026).standard_normal((100000,2))
z.astype('<f8').tofile('target/draws.bin')
rust=native('target/release/kernel')
clang=native('target/reference')
rows=[]
for _ in range(8):
    start=time.perf_counter()
    result=numpy_psa(z)
    rows.append((time.perf_counter()-start,float(result)))
python=record(rows)
for item in (clang,python):
    if item["sum_qaly"] != rust["sum_qaly"]:
        raise ValueError("raw QALY checksum mismatch",item,rust)
    item['speedup_rust']=item['median_seconds']/rust['median_seconds']
checksums={round(item['sum_qaly']*1e6) for item in (rust,clang,python)}
if len(checksums)!=1:
    raise ValueError(checksums)
cpu=output('sysctl','-n','machdep.cpu.brand_string') if sys.platform=='darwin' else platform.processor() or output('uname','-m')
report=dict(host=platform.platform(),cpu=cpu,rustc=output('rustc','-V'),clang_version=output('clang','--version').splitlines()[0],
            python_version=platform.python_version(),numpy_version=np.__version__,scipy_version=scipy.__version__,
            scipy_checks=checks,draws=100000,cycles=240,seed=2026,warmups=1,checksum_micro_qaly=checksums.pop(),
            rust=rust,clang=clang,python=python)
Path('benchmarks/results.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
